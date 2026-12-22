import tempfile
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from mana.agent.control import Control, ExecutionClock, Interrupted

class DesktopLifecycleTests(unittest.TestCase):
    @unittest.skipUnless(os.name=='nt','Win32 window enumeration')
    def test_enumeration_never_sends_gettext_to_own_overlay(self):
        from mana.agent import desktop_windows as w
        own,external=101,102
        def windows(cb,unused):
            for h in (own,external):cb(h,None)
        def title(h):
            self.assertEqual(h,external)
            return 'Client'
        with patch.object(w.win32gui,'EnumWindows',side_effect=windows),patch.object(w.win32gui,'IsWindowVisible',return_value=True),patch.object(w.win32process,'GetWindowThreadProcessId',side_effect=lambda h:(1,os.getpid() if h==own else os.getpid()+1)),patch.object(w.win32gui,'GetWindowText',side_effect=title),patch.object(w.win32gui,'GetClassName',return_value='Client'):
            rows=list(w.WindowsDesktop().windows())
        self.assertEqual([(h,t) for h,_,t in rows],[(external,'Client')])

    def test_pending_approval_pauses_active_clock_and_cancellation_still_works(self):
        now=[30.]
        with tempfile.TemporaryDirectory() as d,patch('mana.agent.control.time.monotonic',side_effect=lambda:now[0]):
            c=Control(Path(d));c.clock=ExecutionClock()
            now[0]+=3
            def cancel(_):
                now[0]+=950
                (Path(d)/'cancel.request').touch()
            with patch('mana.agent.control.time.sleep',side_effect=cancel),self.assertRaises(Interrupted):
                c.interact('approval',dict(tool='desktop_focus'))
            self.assertEqual(c.clock.seconds(),(3.,950.))
            now[0]+=8
            self.assertEqual(c.clock.seconds(),(11.,950.))
            from mana.agent.storage import read_json
            self.assertEqual(read_json(Path(d)/'interaction.json')['status'],'cancelled')
