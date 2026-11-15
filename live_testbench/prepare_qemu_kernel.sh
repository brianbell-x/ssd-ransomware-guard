#!/usr/bin/env bash
# Create one disposable NVMe-capable kernel using pinned Ubuntu 24.04 packages.
set -euo pipefail

[[ ${EUID} -eq 0 ]] || { echo "Run with sudo -n $0" >&2; exit 2; }

BASE=/var/tmp/ssd-guard-e2e
BUILD=$BASE/kernel-build
SOURCE=$BASE/linux-source-6.8.0
export DEBIAN_FRONTEND=noninteractive

apt-get update
apt-get install -y --no-install-recommends \
  qemu-system-x86 qemu-utils linux-source-6.8 build-essential \
  bc bison flex libelf-dev libssl-dev cpio

mkdir -p "$BASE"
[[ -d $SOURCE ]] || tar -xf /usr/src/linux-source-6.8.0.tar.bz2 -C "$BASE"

if [[ ! -f $BUILD/.config ]]; then
  make -C "$SOURCE" O="$BUILD" x86_64_defconfig
  "$SOURCE/scripts/config" --file "$BUILD/.config" \
    -e PCI -e BLOCK -e NVME_CORE -e BLK_DEV_NVME -e KEYS -d SECURITY \
    -d R8169 -d E1000 -d E1000E -d IGB -d IXGBE -d I40E -d WERROR \
    -e SECURITY -e KEY_NOTIFICATIONS
  make -C "$SOURCE" O="$BUILD" olddefconfig
fi

REQUIRED_SYMS='PCI|BLOCK|NVME_CORE|BLK_DEV_NVME|EXT4_FS|DEVTMPFS_MOUNT|VIRTIO_BLK|VIRTIO_PCI'
grep -E "^CONFIG_(${REQUIRED_SYMS})=y$" "$BUILD/.config"

make -C "$SOURCE" O="$BUILD" -j"$(nproc)" bzImage
sha256sum "$BUILD/arch/x86/boot/bzImage" "$BUILD/.config"
