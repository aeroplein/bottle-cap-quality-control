from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock,PropertyMock,patch
from itertools import chain,repeat
import streamlit as st
from streamlit.testing.v1 import AppTest
from station import Station,Journal


class PanelTest(TestCase):
    def setUp(self):
        st.cache_resource.clear()

    def test_mode_unlocks_when_loading_finishes_during_render(self):
        with TemporaryDirectory() as tmp:
            s=Station(Journal(Path(tmp)))
            s.experiment=True
            s.thread=Mock()
            s.thread.is_alive.return_value=True
            s.port,s.index,s.model,s.session='COM9',1,'ResNet18','sample'
            with patch('station.Station',return_value=s), \
                 patch.object(Station,'state',new_callable=PropertyMock,create=True) as state:
                state.side_effect=chain(['loading'],repeat('idle'))
                app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'operator_panel.py'),default_timeout=15).run()
                self.assertFalse(app.exception)
                self.assertFalse(next(x for x in app.radio if x.label=='Operating mode').disabled)

    def test_switch_mode_while_connected(self):
        with TemporaryDirectory() as tmp:
            s=Station(Journal(Path(tmp)))
            s.state='idle'
            s.experiment=True
            s.thread=Mock()
            s.thread.is_alive.return_value=True
            s.port,s.index,s.model,s.session='COM9',1,'ResNet18','sample'
            with patch('station.Station',return_value=s):
                app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'operator_panel.py'),default_timeout=15).run()
                mode=next(x for x in app.radio if x.label=='Operating mode')
                self.assertFalse(mode.disabled)
                mode.set_value('Automatic').run()
                self.assertFalse(app.exception)
                self.assertFalse(s.experiment)
                self.assertEqual(s.state,'ready')
                next(x for x in app.radio if x.label=='Operating mode').set_value('Experiment').run()
                self.assertTrue(s.experiment)
                self.assertEqual(s.state,'idle')

    def test_registration_timeout_and_observation(self):
        with TemporaryDirectory() as tmp:
            s=Station(Journal(Path(tmp)))
            s.state='idle'
            s.experiment=True
            s.thread=Mock()
            s.thread.is_alive.return_value=True
            s.port,s.index,s.model,s.session='COM9',1,'ResNet18','sample'
            s.log.register('K007','defect','Dent')
            with patch('station.Station',return_value=s):
                app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'operator_panel.py'),default_timeout=15).run()
                self.assertFalse(app.exception)
                next(x for x in app.selectbox if x.label=='Physical cap').select('K007').run()
                next(x for x in app.button if x.label=='Prepare pass').click().run()
                self.assertEqual(s.pending['truth'],'defect')
                s.last={'pass_id':'one'}
                s.state='timeout'
                app.run()
                self.assertTrue(app.error)
                next(x for x in app.button if x.label=='Retry').click().run()
                self.assertEqual(s.action,'retry')
                s.action=None
                s.state='observe'
                s.last=dict(pass_id='two',decision='defect',score=.8,threshold=.5)
                app.run()
                next(x for x in app.button if x.label=='Defective').click().run()
                self.assertEqual(s.action,'defect')
                self.assertFalse(app.exception)
                app.run()
