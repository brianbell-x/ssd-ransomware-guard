"""Transport accounting regressions for the guest-vs-readout boundary."""

from compiler.c_bridge import CSsdGuardEngine
from ftl_sim.cow_ftl import CoWFTLDrive
from ftl_sim.state_machine import TimeMachineController
from live_testbench.nbd_cow_server import NbdCowFtlServer


def test_guest_vs_readout_accounting() -> None:
    drive = CoWFTLDrive(num_lbas=1024, op_ratio=0.25)
    engine = CSsdGuardEngine()
    try:
        controller = TimeMachineController(drive=drive, engine=engine)
        server = NbdCowFtlServer(drive, controller)

        server.guest_active = False
        assert server.target.host_status().host_reads_issued == 0
        assert server._exec_read_range(0, 4096) == drive.read_lba_bytes(0)
        assert server.target.host_status().host_reads_issued == 0

        server.guest_active = True
        _ = server._exec_read_range(0, 4096)
        assert server.target.host_status().host_reads_issued == 1
    finally:
        engine.close()
