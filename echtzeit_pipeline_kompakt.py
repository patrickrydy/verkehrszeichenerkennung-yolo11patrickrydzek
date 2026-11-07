"""
Mit KI-Unterstuetzung ueberarbeitet: kompakte YOLO-Videopipeline.
Erkennt Verkehrszeichen waehrend des Abspielens; keine vorberechnete Wiedergabe.
Abgeleitete Fassung, kein Ersatz fuer das historische Messskript.
P = Pause/Fortsetzen, Q = Beenden (Videofenster muss den Fokus haben).
Die Wiedergabe ist hoechstens so schnell wie die Quell-FPS; bei langsamer
Inferenz entsprechend langsamer. Echtzeitgeschwindigkeit ist nicht garantiert.
Standard: Lauf 9, imgsz 1280, conf 0.60, wie aktuelle Demo.
Objektbasierte Demo-Stabilisierung: EMA 0.6, 5 aus 7, Hold 6, Match-IoU 0.25.
Beschriftung wie Demo: Name + Median-Score; bei gehaltenen Boxen nur Name.

Im YOLo-Projektordner:
python echtzeit_pipeline_kompakt.py --source Eigenewebcammaterial/dashcam1.MOV
Standardgeraet mps (Apple); alternativ --device cpu oder --device 0 (CUDA).
"""
# Standardbibliothek: Kommandozeile, Mathematik, Zeitmessung und Dateipfade.
import argparse
import math
import time
# Counter zaehlt Treffer; deque begrenzt den Verlauf auf das Bestaetigungsfenster.
from collections import Counter, deque
from pathlib import Path

# OpenCV fuer Video, Fenster und Zeichnen; NumPy fuer Boxberechnungen.
import cv2
import numpy as np
# Ultralytics laedt das Modell und fuehrt die Erkennung aus.
from ultralytics import YOLO


# Nur die bekannte Metadaten-Fehlklasse aus dem Export ausblenden.
def is_junk_class(name: str) -> bool:
    return name.strip() == 'The dataset includes 3694 images.'

# Umlaute fuer die OpenCV-Standardschrift lesbar ersetzen.
def text_ascii(text):
    for a, b in [('ä', 'ae'), ('ö', 'oe'), ('ü', 'ue'), ('Ä', 'Ae'),
                 ('Ö', 'Oe'), ('Ü', 'Ue'), ('ß', 'ss')]:
        text = text.replace(a, b)
    return text.encode('ascii', 'replace').decode('ascii')

class SpatialStabilizer:
    """Heuristische 1:1-Zuordnung, EMA und 5-aus-7-Bestaetigung je Objekt/Klasse.

    Fehlende Frames zaehlen als fehlende Evidenz. Aktivierung schon beim
    fuenften Treffer moeglich, kein kuenstliches Warten auf 7 volle Frames.
    Bestaetigte Ausgabe bei Aussetzern maximal hold_frames; Haltestatus bleibt im Log.
    """
    def __init__(self, fps, alpha=.6, confirm_hits=5, confirm_window=7,
                 hold_frames=6, match_iou=.25):
        if not math.isfinite(fps) or fps <= 0 or not 0 < alpha <= 1:
            raise ValueError('FPS muss positiv, alpha in (0,1] sein.')
        if not 2 <= confirm_hits <= confirm_window <= 120 or not 0 <= hold_frames <= 120 or not 0 < match_iou <= 1:
            raise ValueError('2 <= confirm_hits <= confirm_window <= 120; hold_frames 0..120; match_iou in (0,1].')
        self.fps, self.alpha = fps, alpha
        self.confirm_hits, self.confirm_window = confirm_hits, confirm_window
        self.max_missed, self.match_iou = hold_frames, match_iou
        # Jedes raeumlich zugeordnete Objekt bekommt einen eigenen Verlauf und eine ID.
        self.tracks, self.next_id, self.frame_index = {}, 1, -1

    @staticmethod
    # Vergleicht Ueberlappung (IoU), Mittelpunktabstand und Groessenverhaeltnis.
    def geometry(a, b):
        aw, ah = max(1., a[2]-a[0]), max(1., a[3]-a[1])
        bw, bh = max(1., b[2]-b[0]), max(1., b[3]-b[1])
        inter = max(0., min(a[2],b[2])-max(a[0],b[0])) * max(0., min(a[3],b[3])-max(a[1],b[1]))
        iou = inter / max(1., aw*ah+bw*bh-inter)
        distance = float(np.linalg.norm((a[:2]+a[2:])/2-(b[:2]+b[2:])/2))
        norm = distance / max(math.hypot(aw,ah), math.hypot(bw,bh), 1.)
        ratio = max(aw*ah,bw*bh) / max(1.,min(aw*ah,bw*bh))
        return iou, norm, ratio

    def update(self, detections, size):
        # Ein Schritt je verarbeitetem Frame, nicht je Sekunde; Pause erhoeht nichts.
        self.frame_index += 1
        w, h = size
        # Boxen an Bildgrenzen anpassen und ungueltige Koordinaten verwerfen.
        ds = []
        for d in detections:
            box = np.array(d['xyxy'], dtype=float)
            box[[0,2]] = np.clip(box[[0,2]], 0, w-1)
            box[[1,3]] = np.clip(box[[1,3]], 0, h-1)
            if not np.all(np.isfinite(box)) or box[2] <= box[0] or box[3] <= box[1]:
                continue
            ds.append({**d, 'xyxy': box.tolist()})
        # Raeumlich passende Kandidaten sammeln, unabhaengig von Klassenwechseln.
        pairs = []
        for tid, track in self.tracks.items():
            # Prueft vorhandene bzw. legt spaeter neue raeumliche Zuordnungen an.
            for j, d in enumerate(ds):
                iou, dist, ratio = self.geometry(track['last_box'], np.array(d['xyxy']))
                if ratio <= 3 and dist <= .65 and (iou >= self.match_iou or (dist <= .35 and ratio <= 2.5)):
                    pairs.append((iou-.1*dist, tid, j))
        # Beste Paare zuerst; jeder Track und jede Erkennung werden nur einmal zugeordnet.
        used_tracks, used_dets = set(), set()
        for _, tid, j in sorted(pairs, key=lambda v: (-v[0],v[1],v[2])):
            if tid in used_tracks or j in used_dets:
                continue
            self._observe(self.tracks[tid], ds[j])
            used_tracks.add(tid); used_dets.add(j)
        # Ohne Zuordnung fehlende Evidenz eintragen; nach mehr als sechs Aussetzern loeschen.
        for tid in list(self.tracks):
            if tid not in used_tracks:
                t = self.tracks[tid]
                t['missed'] += 1
                t['history'].append(None)
                t['current_class'] = None
                if t['missed'] > self.max_missed:
                    del self.tracks[tid]
        # Prueft vorhandene bzw. legt spaeter neue raeumliche Zuordnungen an.
        for j, d in enumerate(ds):
            if j not in used_dets:
                tid = self.next_id; self.next_id += 1
                box = np.array(d['xyxy'],dtype=float)
                t = {'id': tid, 'box': box.copy(), 'last_box': box.copy(),
                     'history': deque(maxlen=self.confirm_window), 'missed': 0, 'confirmed': False,
                     'class_id': None, 'current_class': None, 'last_supported_frame': -1}
                self.tracks[tid] = t
                self._observe(t, d)
        # Nur bestaetigte und noch ausreichend aktuell unterstuetzte Objekte ausgeben.
        visible = []
        for tid, t in sorted(self.tracks.items()):
            if not t['confirmed']:
                continue
            cid = t['class_id']
            # Auch ein alter Klassenname darf nicht unbegrenzt weiterleben.
            if self.frame_index-t['last_supported_frame'] > self.max_missed:
                continue
            # Score: Median passender Klassentreffer in den letzten FUENF Verlaufseintraegen.
            # Nicht verwechseln mit den letzten fuenf Treffern oder dem 7-Frame-Bestaetigungsfenster.
            votes = [v for v in list(t['history'])[-5:] if v is not None and v['class_id']==cid]
            # held bedeutet: aktuell keine zugeordnete Erkennung; Box wird kurz gehalten.
            held = t['missed'] > 0
            # class_held bedeutet: Objekt gesehen, aber aktuelle Klasse weicht vom stabilen Namen ab.
            class_held = not held and t['current_class'] != cid
            # Keine Confidence einer ANDEREN aktuellen Klasse auf das stabile Label kleben.
            median = float(np.median([v['confidence'] for v in votes])) if votes and not held and not class_held else None
            visible.append({'track_id': tid, 'xyxy': t['box'].tolist(), 'class_id': cid,
                            'label': t['label'], 'confidence_median': median,
                            'held': held, 'missed_frames': t['missed'], 'class_held': class_held,
                            'class_support_in_window': sum(v is not None and v['class_id']==cid for v in t['history'])})
        return visible

    def _observe(self, t, d):
        box = np.array(d['xyxy'],dtype=float)
        _, motion, _ = self.geometry(t['last_box'],box)
        # Grosse Bewegung nicht durch alte Koordinaten verschleppen.
        # EMA: 60 Prozent neue und 40 Prozent bisherige Box; grosse Bewegung direkt uebernehmen.
        t['box'] = box.copy() if motion > .5 else self.alpha*box+(1-self.alpha)*t['box']
        t['last_box'] = box.copy()
        t['missed'] = 0
        t['history'].append(d)
        t['current_class'] = d['class_id']
        votes = Counter(v['class_id'] for v in t['history'] if v is not None)
        # Klassen sammeln ihre EIGENEN Treffer, nie Evidenz einer anderen Klasse.
        winner = max(votes, key=lambda c: (votes[c], c==t['class_id']))
        # Dieselbe Klasse braucht fuenf Treffer innerhalb von sieben Frames.
        # Andere Klassen liefern dafuer keine Treffer; Aktivierung schon beim fuenften moeglich.
        if votes[winner] >= self.confirm_hits:
            if t['class_id'] is None or winner == t['class_id'] or votes[winner] > votes.get(t['class_id'],0):
                t['class_id'] = winner
                t['label'] = next(v['label'] for v in reversed(t['history'])
                                  if v is not None and v['class_id']==winner)
                t['confirmed'] = True
        if t['confirmed'] and t['class_id'] == d['class_id']:
            t['last_supported_frame'] = self.frame_index

# YOLO-Ausgabe in Box, Klasse, Name und Konfidenz umwandeln.
# Konfidenz ist keine hier nachgewiesene kalibrierte Trefferwahrscheinlichkeit.
def raw_detections(res, names):
    return [{'xyxy': box, 'class_id': int(c), 'label': names[int(c)], 'confidence': float(p)}
            for box,c,p in zip(res.boxes.xyxy.tolist(),res.boxes.cls.int().tolist(),res.boxes.conf.tolist())
            if not is_junk_class(names[int(c)])]

# Boxen und kompakte Labels zeichnen, ohne FPS-/Messanzeigen.
def draw_detections(image, detections, sx=1., sy=1.):
    h,w = image.shape[:2]
    for d in detections:
        a,b,c,e = d['xyxy']
        x1,y1 = max(0,min(w-1,round(a*sx))),max(0,min(h-1,round(b*sy)))
        x2,y2 = max(0,min(w-1,round(c*sx))),max(0,min(h-1,round(e*sy)))
        if x2<=x1 or y2<=y1: continue
        cv2.rectangle(image,(x1,y1),(x2,y2),(0,255,255),3)
        # Kompakt: nur Name und vorhandener klassenrichtiger Score.
        score = d.get('confidence_median')
        # Bei gehaltenen Boxen/Klassennamen keinen veralteten Score zeigen: nur den Namen.
        show_score = (not d.get('held') and not d.get('class_held')
                      and score is not None and math.isfinite(score))
        suffix = f' {score:.2f}' if show_score else ''
        max_width = min(440, w-16)
        # Namen bei Bedarf kuerzen; Score bleibt auf derselben Zeile sichtbar.
        name = text_ascii(d['label'])
        shortened = False
        while name and cv2.getTextSize(name + ('...' if shortened else '') + suffix,
                                      cv2.FONT_HERSHEY_SIMPLEX, .65, 2)[0][0] > max_width:
            name = name[:-1].rstrip()
            shortened = True
        lines = [name + ('...' if shortened else '') + suffix]
        bw = max((cv2.getTextSize(t,cv2.FONT_HERSHEY_SIMPLEX,.65,2)[0][0] for t in lines),default=10)+12
        bh = len(lines)*25+8
        bx = max(0,min(x1,w-bw));by = y1-bh-3 if y1>=bh+3 else y2+4
        by = max(0,min(by,h-bh))
        cv2.rectangle(image,(bx,by),(min(w-1,bx+bw),min(h-1,by+bh)),(12,12,12),-1)
        for j,line in enumerate(lines):
            cv2.putText(image,line,(bx+6,by+23+25*j),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
    return image

def play_video(source, model_path, conf=0.60, imgsz=1280, device="mps"):
    if not Path(source).is_file():
        raise ValueError(f"Videodatei nicht gefunden: {source}")
    if not Path(model_path).is_file():
        raise ValueError(f"Modelldatei nicht gefunden: {model_path}")
    if not 0 <= conf <= 1 or imgsz <= 0:
        raise ValueError("conf muss zwischen 0 und 1 liegen; imgsz muss positiv sein.")

    # Modell einmal laden. Relative Pfade beziehen sich auf den Arbeitsordner,
    # nicht automatisch auf den Ordner dieser Skriptdatei.
    model = YOLO(str(model_path))
    # Nur die Videodatei oeffnen; keine Webcam und keine Videoausgabe.
    cap = cv2.VideoCapture(str(source))
    window = "Verkehrszeichenerkennung - P: Pause | Q: Ende"
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Video konnte nicht geoeffnet werden: {source}")
        # Quell-FPS begrenzen die Wiedergabe nach oben. Langsame Inferenz macht sie
        # langsamer; hier werden keine Frames uebersprungen. Keine Echtzeitgarantie.
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0  # Nur Wiedergabetakt bei fehlender FPS-Angabe.
        period = 1.0 / fps
        # Exakt die Stabilisierungsparameter der aktuellen Demo verwenden.
        stabilizer = SpatialStabilizer(fps, alpha=.6, confirm_hits=5,
                                       confirm_window=7, hold_frames=6, match_iou=.25)
        paused = False
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)

        while True:
            started = time.perf_counter()
            # In Pause weder Frame lesen noch YOLO oder Objektverlauf aktualisieren.
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                # Jetzt auf dem aktuellen Bild inferieren: keine vorberechnete Wiedergabe.
                result = model.predict(frame, conf=conf, imgsz=imgsz,
                                       device=device, verbose=False)[0]
                height, width = frame.shape[:2]
                # Rohfunde objektbezogen stabilisieren und danach auf das Bild zeichnen.
                detections = stabilizer.update(raw_detections(result, model.names), (width, height))
                draw_detections(frame, detections)
                cv2.imshow(window, frame)

            # Kurze GUI-Schritte halten Q/P auch waehrend der Wartezeit reaktiv.
            # Eine laufende Inferenz selbst kann erst danach unterbrochen werden.
            deadline = started + (0.02 if paused else period)
            while True:
                key = cv2.waitKey(1) & 0xFF
                # Q beendet; auch das Schliessen des Fensters beendet die Schleife.
                if key in (ord("q"), ord("Q")):
                    return
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    return
                # P schaltet Pause/Fortsetzen um; das Videofenster braucht Tastaturfokus.
                if key in (ord("p"), ord("P")):
                    paused = not paused
                    break
                if time.perf_counter() >= deadline:
                    break
    finally:
        # Auch nach Fehlern und beim Beenden Videoressourcen freigeben.
        cap.release()
        cv2.destroyAllWindows()


# Kommandozeile: Videopfad erforderlich, weitere Parameter optional.
# --conf filtert Rohfunde; die zeitliche Bestaetigung ist davon getrennt.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO-Erkennung beim Abspielen einer Videodatei")
    parser.add_argument("--source", required=True, help="Pfad zur Videodatei (keine Webcam)")
    parser.add_argument("--model", default="runs/detect/9_yolo11s_gtsdb_synth-2/weights/best.pt")
    parser.add_argument("--conf", type=float, default=0.60)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--device", default="mps", help="mps (Apple), cpu oder 0 (CUDA)")
    args = parser.parse_args()
    play_video(args.source, args.model, args.conf, args.imgsz, args.device)
