"""Disposable C-Tor testing network. Only Tor opens OR, directory and proxy ports."""
from contextlib import contextmanager, ExitStack
import json
import os
import sys
from pathlib import Path
import secrets
import subprocess as sp
import time


@contextmanager
def private_tor(root):
    # No public authorities or fallback directories. Use a separate client Tor
    # so every call traverses real intro and rendezvous circuits.
    # Keep the contiguous listener range below Linux ephemeral source ports.
    base = 15000 + secrets.randbelow(17000)
    auth = root / 'authority'
    keys = auth / 'keys'
    keys.mkdir(parents=True, mode=0o700)
    auth.chmod(0o700)
    quiet = dict(stdout=sp.DEVNULL, stderr=sp.DEVNULL)
    sp.run(['tor-gencert', '--create-identity-key', '--passphrase-fd', '0'],
           cwd=keys, input=secrets.token_hex(32).encode() + b'\n', check=True, **quiet)
    certificate = (keys / 'authority_certificate').read_text()
    v3id = certificate.split('fingerprint ')[1].splitlines()[0]
    sp.run(['tor', '-f', '-', '--list-fingerprint', '--DataDirectory', auth,
            '--Nickname', 'pilot', '--ORPort', str(base), '--Address', '127.0.0.1'],
           input=b'', check=True, **quiet)
    identity = (auth / 'fingerprint').read_text().split()[1]
    common = f'''TestingTorNetwork 1
DirAuthority pilot orport={base} v3ident={v3id} 127.0.0.1:{base+1} {identity}
UseDefaultFallbackDirs 0
Address 127.0.0.1
SafeLogging 1
ContactInfo local-test
NumCPUs 1
# C-Tor accounts up to 98 MB for a single LZMA consensus compressor.
# A smaller queue budget tears down healthy intro circuits during voting.
MaxMemInQueues 512 MB
AssumeReachable 1
DoSCircuitCreationEnabled 0
DoSConnectionEnabled 0
LearnCircuitBuildTimeout 0
CircuitBuildTimeout 10
NumEntryGuards 3
ServerDNSDetectHijacking 0
ServerDNSTestAddresses
EnforceDistinctSubnets 0
ClientUseIPv6 0
TestingV3AuthInitialVotingInterval 10
TestingV3AuthInitialVoteDelay 2
TestingV3AuthInitialDistDelay 2
V3AuthVotingInterval 20
V3AuthVoteDelay 3
V3AuthDistDelay 3
TestingAuthDirTimeToLearnReachability 1
# Avoid a median-uptime split of the tiny test fleet in the first vote.
AuthDirVoteStableGuaranteeMinUptime 1 seconds
AuthDirFastGuarantee 1 KB
TestingDirAuthVoteGuard *
TestingDirAuthVoteHSDir *
TestingMinTimeToReportBandwidth 0
ExitRelay 0
DNSPort 0
ExitPolicy reject *:*
Log notice stdout
'''
    with ExitStack() as stack:
        children = []

        def start(path, config):
            path.mkdir(mode=0o700, exist_ok=True)
            log = stack.enter_context((path / 'bootstrap').open('wb'))
            proc = sp.Popen(['tor', '-f', '-', '--DataDirectory', path,
                             '--__OwningControllerProcess', str(os.getpid())],
                            stdin=sp.PIPE, stdout=log, stderr=sp.STDOUT)
            children.append(proc)
            proc.stdin.write((common + config).encode())
            proc.stdin.close()

        def stop():
            for child in children:
                child.kill()
            for child in children:
                child.wait()

        stack.callback(stop)
        # Enough independent relays for guards, vanguards, HSDirs, intro and
        # rendezvous paths even while the next consensus is rolling out.
        for i in range(16):
            role = ('AuthoritativeDirectory 1\nV3AuthoritativeDirectory 1\n' if not i else '')
            start(root / f'relay{i}' if i else auth, f'''SocksPort 0
Nickname relay{i}
ORPort 127.0.0.1:{base+2*i}
DirPort 127.0.0.1:{base+2*i+1}
{role}''')
        for i in range(2):
            start(root / f'edge{i}', f'''ClientOnly 1
SocksPort 127.0.0.1:{base+40+i} IsolateSOCKSAuth OnionTrafficOnly
ControlPort 127.0.0.1:{base+42+i}
CookieAuthentication 1
''')
        deadline = time.monotonic() + 125
        while not all(b'Bootstrapped 100%' in (root / f'edge{i}' / 'bootstrap').read_bytes()
                      for i in range(2)):
            if any(p.poll() is not None for p in children) or time.monotonic() > deadline:
                raise RuntimeError('bootstrap')
            time.sleep(.25)
        yield (base+40, base+42, root / 'edge0' / 'control_auth_cookie', base+41)


if __name__ == '__main__':
    with private_tor(Path(sys.argv[1])) as ports:
        print(json.dumps(list(map(str, ports))), flush=True)
        sys.stdin.read()
