import sys
import unittest
from unittest.mock import patch


@unittest.skipUnless(sys.platform == "win32", "Win32 title-bar hit testing")
class CaptionTests(unittest.TestCase):
    def setUp(self):
        from mana.agent import desktop_windows as desktop
        self.backend = desktop.WindowsDesktop()
        self.desktop = desktop
        self.target = 41
        self.gui = self.start(patch.object(desktop, "win32gui"))
        self.api = self.start(patch.object(desktop, "win32api"))
        self.start(patch.object(desktop, "input_held", return_value=False))
        self.start(patch.object(self.backend, "identity", return_value=((2, 3), "fixture")))
        self.start(patch.object(self.backend, "focused", return_value=True))
        self.send = self.start(patch.object(desktop, "inject"))
        self.gui.GetWindowRect.return_value = (0, 0, 480, 320)
        self.gui.ClientToScreen.return_value = (0, 0)
        self.gui.GetForegroundWindow.return_value = 99
        self.gui.WindowFromPoint.return_value = self.target
        self.gui.GetCursorPos.side_effect = lambda: self.api.SetCursorPos.call_args.args[0]

    def start(self, p):
        self.addCleanup(p.stop)
        return p.start()

    def test_custom_chrome_with_caption_inside_client(self):
        self.gui.SendMessageTimeout.side_effect = lambda h, m, w, pos, *a: (
            1, self.desktop.win32con.HTCAPTION if (pos & 0xffff) == 300 else self.desktop.win32con.HTCLIENT
        )
        self.assertTrue(self.backend.activate_caption(self.target))
        self.send.assert_called_once()

    def test_content_and_caption_buttons_are_never_clicked(self):
        for hit in (self.desktop.win32con.HTCLIENT, self.desktop.win32con.HTCLOSE):
            self.gui.SendMessageTimeout.return_value = (1, hit)
            self.assertFalse(self.backend.activate_caption(self.target))
        self.send.assert_not_called()

    def test_caption_between_toolbar_controls_away_from_centre(self):
        self.gui.SendMessageTimeout.side_effect=lambda h,m,w,pos,*a: (
            1,self.desktop.win32con.HTCAPTION if 130 <= (pos & 0xffff) <= 140 else self.desktop.win32con.HTCLIENT)
        self.assertTrue(self.backend.activate_caption(self.target))
        self.send.assert_called_once()

    def test_overlay_appears_after_cursor_move(self):
        self.gui.WindowFromPoint.side_effect = [self.target, 67]
        self.gui.SendMessageTimeout.return_value = (1, self.desktop.win32con.HTCAPTION)
        self.assertFalse(self.backend.activate_caption(self.target))
        self.send.assert_not_called()

    def test_caption_hosted_by_child_of_the_target(self):
        self.gui.WindowFromPoint.return_value = 57
        self.gui.GetAncestor.return_value = self.target
        self.start(patch.object(self.desktop.win32process, 'GetWindowThreadProcessId', return_value=(8, 3)))
        self.gui.SendMessageTimeout.return_value = (1, self.desktop.win32con.HTCAPTION)
        self.assertTrue(self.backend.activate_caption(self.target))
        self.send.assert_called_once()

    def test_child_control_that_reports_client_is_not_a_caption(self):
        self.gui.WindowFromPoint.return_value = 57
        self.gui.GetAncestor.return_value = self.target
        self.start(patch.object(self.desktop.win32process, 'GetWindowThreadProcessId', return_value=(8, 3)))
        self.gui.SendMessageTimeout.side_effect = lambda h,*args: (1, 1 if h == 57 else 2)
        self.assertFalse(self.backend.activate_caption(self.target))
        self.send.assert_not_called()
