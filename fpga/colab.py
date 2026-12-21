"""File-only Pi3 client. Board selection and programming stay with the presenter."""
import base64
import html
import io
import re
import secrets
import time
import urllib.parse


def pi3_client():
    import paramiko
    import requests
    # The public lab publishes a guest login in its WebSSH link. Do not print,
    # save, forward user keys or accept a host key from the network.
    page = requests.get("https://ps1.fpgas.online/fpgas/pi3.html", timeout=12,
                        allow_redirects=False)
    page.raise_for_status()
    match = re.search(r'id="wssh_if".*?src="([^"]+)"', page.text)
    if not match:
        raise RuntimeError("Pi3 guest login unavailable")
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(html.unescape(match[1])).query)
    if (query.get("hostname") != ["10.21.0.103"] or query.get("username") != ["pi"]
            or not query.get("password")):
        raise RuntimeError("Check the official Pi3 connection instructions")
    client = paramiko.SSHClient()
    key = paramiko.Ed25519Key(data=base64.b64decode(
        "AAAAC3NzaC1lZDI1NTE5AAAAIHMjzAEdmdi4eFmtIjdcDJVUNJtNMO3u2Y3NeOD/TlNA"))
    client.get_host_keys().add("[ps1.fpgas.online]:10322", "ssh-ed25519", key)
    try:
        client.connect("ps1.fpgas.online", port=10322, username="pi", allow_agent=False,
                       look_for_keys=False, password=base64.b64decode(query["password"][0]).decode(),
                       timeout=10, auth_timeout=10, banner_timeout=10, channel_timeout=10)
        return client
    except Exception:
        client.close()
        raise


class InboxPort:
    """One fresh input/output pair per trial. No remote command channel."""

    def __init__(self, files, inbox):
        if not re.fullmatch(r"[0-9a-f]{12}", inbox):
            raise ValueError("GROVE_INBOX must be the 12 hex digits printed by the lab worker")
        self.files = files
        files.get_channel().settimeout(15)
        files.chdir("Uploads/grove-" + inbox)

    def write(self, data):
        job = secrets.token_hex(16)
        files = self.files
        with files.open(job+".part", "wx") as f:
            f.set_pipelined(True)
            f.write(data)
        files.rename(job+".part", job+".req")
        deadline = time.monotonic() + 25
        while True:
            try:
                response = files.open(job+".out", "rb")
                break
            except FileNotFoundError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("No FPGA response. Check the Pi3 worker and board.")
                time.sleep(0.2)
        expected = 7 + 128*int.from_bytes(data[4:6], "little")
        with response:
            raw = response.read(expected + 1)
        files.remove(job+".out")
        if len(raw) != expected and raw != b"\x15":
            raise IOError("Unexpected FPGA response length")
        self.response = io.BytesIO(raw)
        return len(data)

    def read(self, size):
        return self.response.read(size)
