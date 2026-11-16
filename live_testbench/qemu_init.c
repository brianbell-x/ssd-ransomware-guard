/* Static PID 1 for the network-isolated test appliance. */
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/reboot.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#define GUEST_LD_SO "/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
#define GUEST_PY_BIN "/opt/python/bin/python3"
#define GUEST_RUNNER "/work/live_testbench/qemu_guest.py"

static void msg(const char *text) {
    ssize_t written = write(1, text, strlen(text));
    (void)written;
}

static int run(char *const argv[]) {
    pid_t pid = fork();
    if (pid == 0) {
        execv(argv[0], argv);
        dprintf(1, "SSD_EXEC_FAIL=%s errno=%d\n", argv[0], errno);
        _exit(127);
    }

    int status = 0;
    if (pid < 0 || waitpid(pid, &status, 0) != pid) {
        return -1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128;
}

static void setup_guest_env(void) {
    int console_fd = open("/dev/console", O_WRONLY);
    if (console_fd > 2) {
        (void)dup2(console_fd, 1);
        (void)dup2(console_fd, 2);
        close(console_fd);
    }

    setenv("PATH", "/opt/python/bin:/bin:/sbin", 1);
    setenv("PYTHONHOME", "/opt/python", 1);
    setenv("PYTHONDONTWRITEBYTECODE", "1", 1);
    setenv("PYTHONPATH", "/work", 1);
    setenv(
        "LD_LIBRARY_PATH",
        "/opt/python/lib:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu",
        1
    );
}

static void mount_base_vfs(void) {
    mkdir("/proc", 0755);
    mkdir("/sys", 0755);
    mkdir("/dev", 0755);
    mkdir("/mnt", 0755);

    mount("proc", "/proc", "proc", 0, NULL);
    mount("sysfs", "/sys", "sysfs", 0, NULL);
    mount("devtmpfs", "/dev", "devtmpfs", 0, NULL);
}

static void run_loader_probes(void) {
    msg("SSD_LOADER_CHECK\n");

    char *ld_check[] = {GUEST_LD_SO, "--list", GUEST_PY_BIN, NULL};
    (void)run(ld_check);

    char *direct_py[] = {
        GUEST_LD_SO,
        GUEST_PY_BIN,
        "-c",
        "import sys;print('SSD_DIRECT_PYTHON',sys.executable)",
        NULL,
    };
    (void)run(direct_py);

    char *probe_py[] = {
        GUEST_PY_BIN,
        "-c",
        "import sys;print('SSD_PYTHON_OK',sys.executable)",
        NULL,
    };
    (void)run(probe_py);
}

int main(void) {
    setup_guest_env();
    mount_base_vfs();
    msg("SSD_GUEST_BOOTED\n");

    if (mount("/dev/nvme0n1", "/mnt", "ext4", 0, NULL) != 0) {
        dprintf(1, "SSD_GUEST_FATAL=mount-nvme-failed errno=%d\n", errno);
        sync();
        reboot(RB_POWER_OFF);
        return 1;
    }

    msg("SSD_GUEST_NVME_MOUNTED\n");
    run_loader_probes();

    char *workload_argv[] = {
        GUEST_LD_SO, GUEST_PY_BIN, GUEST_RUNNER, "SSD_SCENARIO", NULL
    };
    int rc = run(workload_argv);

    umount("/mnt");
    if (mount("/dev/nvme0n1", "/mnt", "ext4", MS_RDONLY, NULL) == 0) {
        msg("SSD_GUEST_RO_REMOUNT=1\n");
        umount("/mnt");
    } else {
        dprintf(1, "SSD_GUEST_RO_REMOUNT=0 errno=%d\n", errno);
    }

    dprintf(1, "SSD_GUEST_WORKLOAD_RC=%d\n", rc);
    sync();
    reboot(RB_POWER_OFF);
    return rc;
}
