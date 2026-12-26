import unittest
from itertools import chain,repeat
from unittest.mock import Mock,patch
from tempfile import TemporaryDirectory
from pathlib import Path
from threading import Thread
from time import sleep
from PIL import Image, ImageDraw
from station import Station,Journal,metrics,export,open_arduino
import serial


def sharp_frame():
    frame = Image.new('RGB', (100, 100))
    draw = ImageDraw.Draw(frame)
    draw.ellipse((6, 6, 94, 94), fill='white')
    return frame


class StationTest(unittest.TestCase):
    @patch('station.Pilot')
    @patch('station.open_arduino')
    def test_preview_retry_keeps_camera(self, connect, pilot):
        s = self.s
        s.port, s.state, s.pending = 'PREVIEW', 'loading', None
        feed = s.feed
        connect.side_effect = [RuntimeError('Port unavailable'), unittest.mock.MagicMock()]
        s.listen = Mock()
        worker = Thread(target=s.connect_camera_session, daemon=True)
        worker.start()
        self.wait('preview')
        s.start_inspection('COM4', 'ResNet18', 5, True, '1')
        self.wait('preview')
        self.assertEqual(s.error, 'Port unavailable')
        s.start_inspection('COM9', 'ResNet18', 4, False, '0')
        worker.join(4)
        s.listen.assert_called_once()
        self.assertIs(s.feed, feed)
        self.assertFalse(s.experiment)
        self.assertEqual(s.error, '')
        connect.assert_called_with('COM9')

    @patch('station.Pilot')
    @patch('station.open_arduino')
    def test_boot_delay_once_for_two_triggers(self, connect, pilot):
        s = self.s
        s.experiment, s.pending = False, None
        s.engine.predict.return_value = dict(decision='ok')
        link = connect.return_value
        link.in_waiting = 0
        link.readline.side_effect = [b'TETIK\n', b'TETIK\n']
        def finish(_):
            if link.write.call_count == 2:
                s.stop.set()
            return 1
        link.write.side_effect = finish
        pilot.return_value = s.engine
        with patch.object(s.stop, 'wait', return_value=False) as wait:
            s.connect_camera_session()
        self.assertEqual([c for c in wait.call_args_list if c.args == (2.0,)],
                         [unittest.mock.call(2.0)])
        self.assertEqual(link.write.call_count, 2)

    @patch('serial.Serial')
    def test_serial_connection_error_is_user_friendly(self, serial_port):
        serial_port.side_effect = serial.SerialException("could not open port: PermissionError(13, 'Access denied')")
        with self.assertRaises(RuntimeError) as error:
            open_arduino('COM4')
        self.assertIn('Cannot connect to the Arduino on COM4', str(error.exception))
        self.assertIn('close any other application', str(error.exception))
        self.assertNotIn('PermissionError', str(error.exception))

    def test_serial_read_failure_stops_without_command(self):
        self.link.readline.side_effect = serial.SerialException('GetOverlappedResult failed')
        with self.assertRaisesRegex(RuntimeError, 'Arduino communication failed on COM9'):
            self.s.listen(self.link)
        self.link.write.assert_not_called()

    def test_serial_write_failure_records_uncertain_outcome(self):
        self.link.write.side_effect = serial.SerialException('write failed')
        with self.assertRaisesRegex(RuntimeError, 'may have reached the Arduino'):
            self.s.inspect(self.link)
        row = self.s.log.rows()[0]
        self.assertEqual(row['state'], 'error')
        self.assertIn('may have reached', row['error'])
        self.assertNotIn('sent', row)
        self.link.write.assert_called_once()

    def setUp(self):
        root=TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.s=s=Station(Journal(Path(root.name)))
        s.index,s.seconds,s.port,s.ok_byte=1,.15,'COM9','1'
        s.model='ResNet18'
        s.engine=Mock(version='test')
        s.engine.predict.return_value=dict(decision='defect',score=.9,threshold=.5)
        detector = patch('station.rounded_region',return_value=((0,0,100,100),.8,False))
        self.detect = detector.start()
        self.addCleanup(detector.stop)
        s.feed=Mock(error=None)
        s.feed.frame_after.return_value=sharp_frame()
        s.experiment=True
        s.state='idle'
        s.arm('K001','defect','Ezik')
        self.link=Mock()
        self.link.write.return_value=1
        self.addCleanup(s.stop.set)

    def wait(self,state):
        for _ in range(150):
            if self.s.state==state:
                return
            sleep(.01)
        self.fail(self.s.state)

    def test_retry(self):
        self.s.feed.frame_after.return_value=None
        s=self.s
        t=Thread(target=s.inspect,args=(self.link,),daemon=True)
        t.start()
        self.wait('timeout')
        self.link.write.assert_not_called()
        s.feed.frame_after.return_value=sharp_frame()
        key=s.last['pass_id']
        s.respond(key,'retry')
        self.wait('observe')
        s.respond(key,'ok')
        self.assertIsNone(s.action)
        s.respond(s.last['pass_id'],'jam')
        t.join(2)
        self.assertFalse(t.is_alive())
        self.link.write.assert_called_once_with(b'0')
        rows=s.log.rows()
        self.assertEqual([r['attempt'] for r in rows],[1,2])
        self.assertEqual(rows[1]['observed'],'jam')
        self.assertEqual(metrics(rows)['mechanical'],0)
        self.assertEqual(metrics(rows)['recall'],1)
        self.assertNotIn('image',rows[0])
        self.assertTrue((s.log.root/rows[1]['image']).exists())
        self.assertIn(b'K001',export(rows))
        named=export([dict(decision='defect',defect_type=k) for k in ('AK','HS','ZW','unknown')]+[dict(decision='ok')]).decode('utf-8-sig').splitlines()
        self.assertEqual(named[1:],['defect,Surface Pit (AK)','defect,Scratch (HS)','defect,Surface Contamination (ZW)',
                                    'defect,unknown','ok,No Defect'])
        s.state='idle'
        s.arm('K001','defect','Ezik')
        self.assertEqual(s.pending['repeat'],2)
        self.assertEqual(s.log.caps()['K001'],('defect','Ezik'))
        with self.assertRaises(ValueError):
            s.log.register('K001','ok','')

    def test_cancel(self):
        self.s.feed.frame_after.return_value=None
        s=self.s
        s.wait_action=Mock(return_value='cancel')
        s.inspect(self.link)
        self.link.write.assert_not_called()
        self.assertEqual(s.log.rows()[0]['action'],'cancel')
        self.assertTrue(s.stop.is_set())

    def test_empty_decision(self):
        self.s.engine.predict.return_value=dict(decision=None)
        with self.assertRaises(ValueError):
            self.s.inspect(self.link)
        self.link.write.assert_not_called()
        self.assertEqual(self.s.log.rows()[0]['state'],'error')

    def test_unarmed(self):
        self.s.pending=None
        self.link.readline.return_value=b'TETIK\n'
        with self.assertRaises(RuntimeError):
            self.s.listen(self.link)
        self.link.write.assert_not_called()

    def test_switch_modes_only_between_passes(self):
        s = self.s
        self.assertFalse(s.set_experiment(False))  # armed cap must be completed
        self.assertTrue(s.experiment)
        s.pending = None
        s.state = 'idle'
        self.assertTrue(s.set_experiment(False))
        self.assertEqual(s.state, 'ready')
        self.assertFalse(s.experiment)
        s.state = 'processing'
        self.assertFalse(s.set_experiment(True))
        s.state = 'ready'
        self.assertTrue(s.set_experiment(True))
        self.assertEqual(s.state, 'idle')

    def test_auto_defect_records_type_after_sending_command(self):
        self.s.experiment = False
        self.s.pending = None
        self.link.in_waiting = 0

        def classify(image):
            self.assertIs(image, self.s.feed.frame_after.return_value)
            self.assertGreater(self.link.write.call_count, 0)
            # The next cap arrives while the first cap's type model is running.
            self.link.in_waiting = 6
            if self.link.write.call_count == 2:
                self.s.stop.set()
            return dict(defect_type_status='predicted', defect_type='AK')

        def read_trigger():
            self.link.in_waiting = 0
            return b'TETIK\n'

        self.link.readline.side_effect = read_trigger
        with patch.object(self.s, 'classify_type', side_effect=classify):
            self.s.listen(self.link)

        self.assertEqual(self.s.last['defect_type'], 'AK')
        self.assertEqual(self.s.log.rows()[0]['defect_type'], 'AK')
        self.assertEqual([call.args for call in self.link.write.call_args_list], [(b'0',), (b'0',)])

    def test_model_with_its_own_type_skips_the_separate_type_model(self):
        self.s.engine.defect_type.return_value = 'AK'
        with patch('defect_types.load_type_classifier') as load:
            row = self.s.classify_type(sharp_frame())
        self.assertEqual((row['defect_type_status'], row['defect_type']), ('predicted', 'AK'))
        load.assert_not_called()

    def test_type_failure_does_not_stop_the_station(self):
        self.s.engine.defect_type.side_effect = FileNotFoundError('head')
        with self.assertLogs('station', 'ERROR'):
            self.assertEqual(self.s.classify_type(sharp_frame()), dict(defect_type_status='unavailable'))

    def test_weak_rim_is_skipped_unless_the_cap_is_pale(self):
        def frame(colour):
            image = Image.new('RGB', (100, 100))
            ImageDraw.Draw(image).ellipse((6, 6, 94, 94), fill=colour)
            return image

        s = self.s
        s.experiment, s.pending = False, None
        s.accept_release_delay_ms = 0
        s.engine.predict.return_value = dict(decision='ok')
        box = (0, 0, 100, 100)
        hand, cap, pale = frame((150, 60, 30)), frame((0, 120, 160)), frame('white')
        for image, rim, used in ((hand, .43, False), (cap, .55, True), (pale, .39, True)):
            s.seconds = .2
            s.feed.frame_after.return_value = image
            with patch('station.rounded_region', return_value=(box, rim, False)), \
                    patch.object(s, 'wait_action', return_value='cancel'):
                s.inspect(self.link)
            row = s.log.rows()[-1]
            self.assertEqual(row['state'], 'sent' if used else 'timeout')
            self.assertEqual('weak_rim_frames' in row, not used)
            s.stop.clear()

    def test_disconnect_during_accept_delay_cancels_release(self):
        s = self.s
        s.experiment, s.pending = False, None
        s.engine.predict.return_value = dict(decision='ok')
        s.accept_release_delay_ms = 480
        with patch.object(s.stop, 'wait', side_effect=lambda _: s.stop.set()) as wait:
            s.inspect(self.link)
        wait.assert_called_once_with(0.48)
        self.link.write.assert_not_called()
        self.assertEqual(s.log.rows()[0]['state'], 'cancelled')

    def test_cap2_confirmed_routes(self):
        s = self.s
        s.experiment, s.pending = False, None
        s.accept_release_delay_ms = 0
        self.link.in_waiting = 0
        s.engine.predict.side_effect = [dict(decision='ok'), dict(decision='defect')]
        messages = iter([b'CAP2\n', b'TETIK\n', b'ACK 1 D', b'10 79\r\n',
                         b'CAP2\n', b'TETIK\n', b'ACK 0 D10 141\n'])

        def receive():
            message = next(messages, None)
            if message is None:
                s.stop.set()
                return b''
            return message

        self.link.readline.side_effect = receive
        with patch.object(s, 'classify_type', return_value=dict(defect_type='HS', defect_type_status='predicted')):
            s.listen(self.link)
        self.assertEqual({r['sent']:r['servo2_target'] for r in s.log.rows()}, {'1':79, '0':141})
        self.assertEqual(s.last_decision['defect_type'], 'HS')

    def test_mismatched_ack_does_not_repeat_command(self):
        s = self.s
        s.experiment, s.pending = False, None
        self.link.readline.side_effect = [b'CAP2\n', b'TETIK\n', b'ACK 1 D10 92\n']
        with self.assertRaisesRegex(RuntimeError, 'D10'):
            s.listen(self.link)
        self.link.write.assert_called_once_with(b'0')
        self.assertEqual(s.log.rows()[0]['state'], 'error')

    def test_auto(self):
        self.s.experiment=False
        self.s.pending=None
        self.s.engine.predict.return_value=dict(decision='ok')
        self.link.in_waiting=0
        self.link.readline.side_effect=[b'TE',b'TIK\n']
        self.link.write.side_effect=lambda data: self.s.stop.set() or 1
        self.s.listen(self.link)
        self.s.engine.predict.assert_called_once_with(self.s.feed.frame_after.return_value)
        self.assertGreaterEqual(self.s.feed.frame_after.call_count,1)
        self.link.write.assert_called_once_with(b'1')
        self.assertEqual(metrics(self.s.log.rows())['n'],0)

    def test_empty_then_partial_then_full(self):
        s=self.s
        s.experiment=False
        s.pending=None
        frames=[Image.new('RGB',(100,100),color) for color in ('white','gray','blue')] + [sharp_frame()]
        s.feed.frame_after.side_effect=chain(frames,repeat(None))
        self.detect.side_effect=[None, ((),.9,True), ((0,0,100,100),.8,False), ((0,0,100,100),.8,False)]
        s.inspect(self.link)
        s.engine.predict.assert_called_once_with(frames[3])
        self.link.write.assert_called_once_with(b'0')

    def test_blurred_cap_times_out_without_sending_command(self):
        self.s.feed.frame_after.side_effect = chain([Image.new('RGB', (100, 100))], repeat(None))
        self.s.wait_action = Mock(return_value='cancel')
        self.s.inspect(self.link)
        row = self.s.log.rows()[0]
        self.assertEqual(row['state'], 'timeout')
        self.assertEqual(row['blurred_frames'], 1)
        self.s.engine.predict.assert_not_called()
        self.link.write.assert_not_called()

    def test_empty_ramp(self):
        self.detect.return_value=None
        self.s.wait_action=Mock(return_value='cancel')
        self.s.inspect(self.link)
        self.s.engine.predict.assert_not_called()
        self.link.write.assert_not_called()

    def test_no_frame(self):
        self.s.feed.frame_after.return_value=None
        self.s.wait_action=Mock(return_value='cancel')
        self.s.inspect(self.link)
        self.link.write.assert_not_called()
        self.assertEqual(self.s.log.rows()[0]['frames'],0)
