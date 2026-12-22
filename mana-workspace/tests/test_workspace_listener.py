"""The public URL must use the port actually held by the personal launcher."""

import errno
import socket
import unittest
from unittest.mock import Mock, patch

from mana.platform.cli import DEFAULT_PORT, personal_listener


class WorkspaceListenerTests(unittest.TestCase):
    def test_browser_blocked_port_from_system_or_user(self):
        for preferred in (0, 6697):
            with self.subTest(preferred=preferred):
                blocked, usable = Mock(), Mock()
                blocked.getsockname.return_value = ("127.0.0.1", 6697)
                usable.getsockname.return_value = ("127.0.0.1", 49153)
                with patch("socket.create_server", side_effect=[blocked, usable]) as create:
                    self.assertIs(personal_listener("127.0.0.1", preferred), usable)
                self.assertEqual([c.args[0][1] for c in create.call_args_list], [0, 0])
                blocked.close.assert_called_once()
                usable.close.assert_not_called()

    def test_default_and_live_conflict(self):
        self.assertEqual(DEFAULT_PORT, 18090)
        with socket.create_server(("127.0.0.1", 0)) as owner:
            preferred = owner.getsockname()[1]
            with personal_listener("127.0.0.1", preferred) as workspace:
                self.assertNotEqual(workspace.getsockname()[1], preferred)
                for server in (owner, workspace):
                    server.settimeout(3)
                    with socket.create_connection(server.getsockname(), timeout=3):
                        server.accept()[0].close()

    def test_windows_excluded_range_and_unrelated_errors(self):
        with socket.create_server(("127.0.0.1", 0)) as available:
            with patch("socket.create_server", side_effect=[OSError(10013, "excluded"), available]) as create:
                self.assertIs(personal_listener("127.0.0.1", DEFAULT_PORT), available)
                self.assertEqual([c.args[0][1] for c in create.call_args_list], [DEFAULT_PORT, 0])
        with patch("socket.create_server", side_effect=OSError(errno.EADDRNOTAVAIL, "bad address")) as create:
            with self.assertRaises(OSError):
                personal_listener("127.0.0.1", DEFAULT_PORT)
            create.assert_called_once()
