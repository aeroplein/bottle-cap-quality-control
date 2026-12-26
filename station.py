"""Local ramp controller. No Streamlit calls or UI reruns in the acquisition loop."""
import csv
import io
import json
import logging
import sqlite3
import numpy as np
from contextlib import contextmanager, closing
from datetime import datetime
from threading import Event, Thread, RLock
from time import monotonic
from uuid import uuid4
from inspection import PROJECT, LIVE_CAMERA_PAUSE, DEFECT_LABELS, NO_DEFECT
from live_inspection import CameraFeed, preview_server
from station_model import Pilot, heat_overlay
from ramp_region import rounded_region

ACCEPT_RELEASE_DELAY_S = 0.25
MIN_CAPTURE_SHARPNESS = 100.0
# rounded_region accepts rims from 0.35 up, which also lets a hand through.
MIN_CAPTURE_RIM = 0.5
# White caps on the white ramp have a weak rim (0.37-0.43 seen), so they keep the lower limit.
PALE_SATURATION = 60
_y, _x = np.ogrid[-79.5:80:1, -79.5:80:1]
_radius = np.hypot(_x, _y) / 80
# The detected crop has a margin around the cap. Measure near its rim.
CAP_RIM = (0.75 <= _radius) & (_radius <= 0.94)


def weak_rim(crop, score):
    """True for a coloured region whose rim is too faint to be a cap, such as a hand."""
    if score >= MIN_CAPTURE_RIM:
        return False
    saturation = np.asarray(crop.convert('RGB').resize((160, 160)).convert('HSV'))[48:112, 48:112, 1]
    return bool(np.median(saturation) >= PALE_SATURATION)


def now():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')


def open_arduino(port):
    import serial
    try:
        return serial.Serial(port,115200,timeout=.1,write_timeout=1)
    except (serial.SerialException, PermissionError) as exc:
        raise RuntimeError(
            f'Cannot connect to the Arduino on {port}. Check the USB cable and selected port, '
            'close any other application using the port, then refresh the port list and try again.'
        ) from exc


def serial_operation(port, operation, *, writing=False):
    """Stop on serial errors; a failed write may still have reached the device."""
    try:
        return operation()
    except OSError as exc:
        outcome = (' The command may have reached the Arduino; check the ramp before reconnecting.'
                   if writing else ' Check the ramp before reconnecting.')
        raise RuntimeError(
            f'Arduino communication failed on {port}. Check the USB cable and power, '
            'close other applications using the port, then refresh the port list and reconnect.'
            + outcome
        ) from exc


class Journal:
    def __init__(self, root=PROJECT/'outputs/station'):
        self.root = root
        root.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS passes(id TEXT PRIMARY KEY, data TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS caps(id TEXT PRIMARY KEY, truth TEXT, kind TEXT)')

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.root/'records.sqlite')) as db, db:
            yield db

    def save(self,row):
        with self.connect() as db:
            db.execute('INSERT OR REPLACE INTO passes VALUES(?,?)',
                       (row['pass_id'],json.dumps(row,allow_nan=False)))

    def rows(self):
        with self.connect() as db:
            return [json.loads(x[0]) for x in db.execute('SELECT data FROM passes ORDER BY rowid')]

    def caps(self):
        with self.connect() as db:
            return {k:(t,d) for k,t,d in db.execute('SELECT * FROM caps ORDER BY id')}

    def register(self,key,truth,kind):
        with self.connect() as db:
            db.execute('INSERT OR IGNORE INTO caps VALUES(?,?,?)',(key,truth,kind))
            if db.execute('SELECT truth,kind FROM caps WHERE id=?',(key,)).fetchone()!=(truth,kind):
                raise ValueError('This ID is registered with a different label.')


def export(rows):
    def named(r):
        kind = NO_DEFECT if r.get('decision') == 'ok' else r.get('defect_type')
        return {**r, 'defect_type': DEFECT_LABELS.get(kind, kind)} if kind else r
    rows = [named(r) for r in rows]
    buf = io.StringIO()
    writer = csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode('utf-8-sig')


def metrics(rows):
    pairs = [(r['truth'],r['decision']) for r in rows if r.get('truth') and r.get('decision')]
    tp,fn,fp,tn = [pairs.count(pair) for pair in [('defect','defect'),('defect','ok'),('ok','defect'),('ok','ok')]]
    def ratio(a,b):
        return round(a/b,4) if b else None
    seen = [r for r in rows if r.get('observed') in ('ok','defect','jam')]
    sent = [r for r in seen if r.get('sent')]
    known = [r for r in seen if r.get('truth')]
    return dict(attempts=len(rows),timeouts=sum(r.get('state')=='timeout' for r in rows),
                n=len(pairs),TP=tp,FN=fn,FP=fp,TN=tn,accuracy=ratio(tp+tn,len(pairs)),
                precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),F1=ratio(2*tp,2*tp+fp+fn),
                mechanical_n=len(sent),mechanical=ratio(sum(r['observed']==r['decision'] for r in sent),len(sent)),
                end_to_end_n=len(known),end_to_end=ratio(sum(r['observed']==r['truth'] for r in known),len(known)))


class Station:
    def __init__(self,journal=None):
        self.log = journal or Journal()
        self.lock = RLock()
        self.stop = Event()
        self.state = 'offline'
        self.error = ''
        self.thread = None
        self.feed = None
        self.pending = None
        self.last = {}
        self.last_decision = {}
        self.ack_required = False
        self.session = ''
        self.experiment = False
        self.action = None
        self.accept_release_delay_ms = round(ACCEPT_RELEASE_DELAY_S * 1000)

    @property
    def running(self):
        return bool(self.thread and self.thread.is_alive())

    def start(self,port,index,model,seconds,experiment,ok_byte):
        with self.lock:
            if self.running:
                return
            self.port,self.index,self.model,self.seconds = port,index,model,seconds
            self.experiment,self.ok_byte = experiment,ok_byte
            self.session = uuid4().hex[:12]
            self.pending,self.action,self.last,self.error = None,None,{},''
            self.last_decision = {}
            self.stop.clear()
            self.state = 'loading'
            self.thread = Thread(target=self.run,daemon=True)
            self.thread.start()

    def arm(self,key,truth,kind):
        with self.lock:
            if self.state!='idle' or not self.experiment:
                return
            self.log.register(key,truth,kind)
            number = 1+sum(r.get('cap_id')==key and r.get('session')==self.session
                           and r.get('attempt')==1 for r in self.log.rows())
            self.pending = dict(cap_id=key,truth=truth,kind=kind,repeat=number)
            self.state = 'armed'

    def set_experiment(self, experiment):
        """Change mode only between passes, keeping camera and serial connected."""
        with self.lock:
            if self.state not in ('idle', 'ready') or self.pending or self.stop.is_set():
                return False
            self.experiment = experiment
            self.state = 'idle' if experiment else 'ready'
            return True

    def respond(self,pass_id,action):
        with self.lock:
            if self.last.get('pass_id')!=pass_id or self.action:
                return
            if ((self.state=='timeout' and action in ('retry','cancel')) or
                (self.state=='observe' and action in ('ok','defect','jam','unknown'))):
                self.action = action

    def wait_action(self,state,row):
        with self.lock:
            self.last,self.state,self.action = row.copy(),state,None
        while not self.stop.wait(.05):
            with self.lock:
                if self.action:
                    return self.action
        return 'cancel' if state=='timeout' else 'unknown'

    def run(self):
        server = cam = None
        try:
            import cv2
            LIVE_CAMERA_PAUSE.unlink(missing_ok=True)
            self.feed = CameraFeed(cv2.VideoCapture(),self.index)
            server = preview_server(self.feed)
            Thread(target=server.serve_forever,daemon=True).start()
            cam = Thread(target=self.feed.run,daemon=True)
            cam.start()
            self.connect_camera_session()
        except Exception as exc:
            self.error = str(exc)
        finally:
            if self.feed:
                self.feed.stop.set()
            if server:
                server.shutdown()
                server.server_close()
            if cam:
                cam.join(timeout=2)
            self.engine = None
            self.state = 'error' if self.error else 'offline'

    def start_inspection(self, port, model, seconds, experiment, ok_byte):
        with self.lock:
            if self.state != 'preview' or self.stop.is_set():
                return
            self.port, self.model, self.seconds = port, model, seconds
            self.experiment, self.ok_byte = experiment, ok_byte
            self.error = ''
            self.state = 'connecting'

    def connect_camera_session(self):
        self.engine = None
        preview = self.port == 'PREVIEW'
        if preview:
            self.state = 'preview'
        while not self.stop.is_set():
            if self.feed.error:
                raise RuntimeError(str(self.feed.error))
            if self.state == 'preview':
                self.stop.wait(.1)
                continue
            try:
                self.engine = Pilot(self.model)
                if self.stop.is_set():
                    return
                if self.feed.error:
                    raise RuntimeError(str(self.feed.error))
                link = open_arduino(self.port)
            except Exception as exc:
                if not preview:
                    raise
                with self.lock:
                    self.error = str(exc) if self.engine is not None else 'Could not load the model. Choose another model and try again.'
                    self.engine = None
                    self.port = 'PREVIEW'
                    self.state = 'preview'
                continue
            with link:
                # Opening the port can reset the Nano. Allow Disconnect during boot.
                if self.stop.wait(2.0):
                    return
                self.listen(link)
            return

    def listen(self,link):
        if self.stop.is_set():
            return
        self.state = 'idle' if self.experiment else 'ready'
        self.ack_required = False
        buf = b''
        while not self.stop.is_set():
            if self.feed.error:
                raise RuntimeError(str(self.feed.error))
            buf += serial_operation(self.port, link.readline)
            if not buf.endswith(b'\n'):
                if len(buf)>128:
                    buf=b''
                continue
            message,buf = buf.strip(),b''
            if message in (b'CAP2', b'CAP2 READY'):
                self.ack_required = True
                continue
            if message!=b'TETIK':
                continue
            with self.lock:
                if self.experiment and not self.pending:
                    self.last = dict(pass_id=uuid4().hex,session=self.session,triggered_at=now(),
                                     state='unarmed',model=self.model)
                    self.log.save(self.last)
                    raise RuntimeError('Trigger received without a label. No command was sent. Reset the ramp and reconnect.')
                self.state = 'capture'
            type_job = self.inspect(link)
            if not self.stop.is_set() and serial_operation(self.port, lambda: link.in_waiting):
                raise RuntimeError('Extra serial data received during the pass. No further command was sent. Check the ramp.')
            if type_job and not self.stop.is_set():
                row, image = type_job
                row.update(self.classify_type(image))
                self.log.save(row)
                self.last = row.copy()
                self.last_decision = self.last
            with self.lock:
                self.pending = None
                self.state = 'idle' if self.experiment else 'ready'

    def read_target(self, link, command):
        deadline = monotonic() + 1
        reply = b''
        while monotonic() < deadline and not self.stop.is_set():
            reply += serial_operation(self.port, link.readline)
            if reply.endswith(b'\n') or len(reply) > 64:
                break
        fields = reply.split()
        if (reply.endswith(b'\n') and len(fields) == 4
                and fields[:3] == [b'ACK', command.encode('ascii'), b'D10']
                and fields[3].isdigit() and int(fields[3]) <= 180):
            return int(fields[3])
        raise RuntimeError('Arduino D10 hedefini doğrulamadı. Komut gönderildi. Rampayı kontrol edin.')

    def inspect(self,link):
        accept_delay_ms = self.accept_release_delay_ms
        trigger = now()
        attempt = 0
        while not self.stop.is_set():
            attempt += 1
            start = monotonic()
            row = dict(self.pending or {},pass_id=uuid4().hex,session=self.session,triggered_at=trigger,
                       started_at=now(),attempt=attempt,port=self.port,camera=self.index,model=self.model,
                       version=self.engine.version,timeout_s=self.seconds,frames=0,state='capture',ok_byte=self.ok_byte)
            self.state = 'capture'
            self.log.save(row)
            try:
                deadline = start+self.seconds
                image = None
                # TETIK establishes presence. Never reuse a pre-trigger preview frame.
                row['capture_mode'] = 'sensor_burst'
                after = start
                best_score = -1
                while not self.stop.is_set():
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        break
                    frame = self.feed.frame_after(after, timeout=min(.3, remaining))
                    if frame is None:
                        self.stop.wait(.02)
                        continue
                    after = monotonic()
                    if after > deadline:
                        break
                    row['frames'] += 1
                    region = rounded_region(frame)
                    if not region or region[2]:
                        continue
                    if weak_rim(frame.crop(region[0]), region[1]):
                        row['weak_rim_frames'] = row.get('weak_rim_frames', 0) + 1
                        continue
                    import cv2
                    patch = np.asarray(frame.crop(region[0]).convert('L').resize((160,160)))
                    sharpness = float(cv2.Laplacian(patch, cv2.CV_32F)[CAP_RIM].var())
                    if sharpness < MIN_CAPTURE_SHARPNESS:
                        row['blurred_frames'] = row.get('blurred_frames', 0) + 1
                        continue
                    if image is None:
                        # Keep looking briefly for a better frame after the first sharp one.
                        deadline = min(deadline, after + .30)
                    quality = region[1] * np.log1p(sharpness)
                    if quality <= best_score:
                        continue
                    image, best_score = frame, quality
                    row['selected_frame'] = row['frames']
                    row['capture_sharpness'] = round(sharpness, 1)

                row['capture_ms'] = round((monotonic()-start)*1000,1)
                if image is not None:
                    path = self.log.root / (row['pass_id']+'.png')
                    image.save(path)
                    row['image'] = path.name
                if self.stop.is_set():
                    row['state']='cancelled'
                    self.log.save(row)
                    return
                if image is None:
                    row['state']='timeout'
                    self.log.save(row)
                    action = self.wait_action('timeout',row)
                    row['action']=action
                    self.log.save(row)
                    if action=='retry':
                        continue
                    self.stop.set()
                    return
                self.state='processing'
                row.update(self.engine.predict(image))
                row['decision_ms']=round((monotonic()-start)*1000,1)
                if row['decision'] not in ('ok','defect'):
                    raise ValueError('No decision available')
                command = self.ok_byte if row['decision']=='ok' else str(1-int(self.ok_byte))
                row['release_delay_ms'] = accept_delay_ms if row['decision'] == 'ok' else 0
                row['state']='before_write'
                self.log.save(row)
                if row['release_delay_ms']:
                    # Give a passing cap time to reach the barrier before releasing it.
                    self.stop.wait(row['release_delay_ms'] / 1000)
                if self.stop.is_set():
                    row['state']='cancelled'
                    self.log.save(row)
                    return
                if serial_operation(self.port, lambda: link.write(command.encode('ascii')), writing=True)!=1:
                    raise IOError('Could not confirm the command was sent. It may have reached the Arduino; check the ramp before reconnecting.')
                row.update(sent=command,state='sent',sent_at=now())
                if self.ack_required:
                    self.log.save(row)
                    row['servo2_target'] = self.read_target(link, command)
                if not self.experiment and row['decision'] == 'defect':
                    row['defect_type_status'] = 'pending'
                self.save_heatmap(row, image)
                self.log.save(row)
                self.last_decision = row.copy()
                if self.experiment:
                    row['observed']=self.wait_action('observe',row)
                    self.log.save(row)
                self.last=row.copy()
                if not self.experiment and row['decision'] == 'defect':
                    return row, image
                return
            except Exception as exc:
                row.update(state='error',error=str(exc))
                self.log.save(row)
                self.last=row.copy()
                if row.get('sent'):
                    self.last_decision = self.last
                raise

    def save_heatmap(self, row, image):
        """Display only: a failure here must not stop an already sent decision."""
        try:
            heat = self.engine.display_heat(image) if hasattr(self.engine, 'display_heat') else None
            if not isinstance(heat, tuple):
                return
            name = row['pass_id']+'_heat.png'
            heat_overlay(image, *heat).save(self.log.root/name)
            row['heatmap'] = name
        except Exception:
            logging.getLogger(__name__).exception('Heatmap could not be saved')

    def classify_type(self, image):
        start = monotonic()
        try:
            kind = self.engine.defect_type(image)
            return dict(defect_type_status='predicted', defect_type=kind, defect_type_model='local-20261225',
                        defect_type_ms=round((monotonic()-start)*1000, 1))
        except Exception:
            logging.getLogger(__name__).exception('Defect type prediction failed')
            return dict(defect_type_status='unavailable')
