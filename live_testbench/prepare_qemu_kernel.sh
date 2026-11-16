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
  kcfg="$SOURCE/scripts/config"
  for sym in PCI BLOCK NVME_CORE BLK_DEV_NVME KEYS; do
    "$kcfg" --file "$BUILD/.config" --enable "$sym"
  done
  for sym in SECURITY R8169 E1000 E1000E IGB IXGBE I40E WERROR; do
    "$kcfg" --file "$BUILD/.config" --disable "$sym"
  done
  "$kcfg" --file "$BUILD/.config" --enable SECURITY --enable KEY_NOTIFICATIONS
  make -C "$SOURCE" O="$BUILD" olddefconfig
fi

REQUIRED_SYMS='PCI|BLOCK|NVME_CORE|BLK_DEV_NVME|EXT4_FS|DEVTMPFS_MOUNT|VIRTIO_BLK|VIRTIO_PCI'
grep -E "^CONFIG_(${REQUIRED_SYMS})=y$" "$BUILD/.config"

make -C "$SOURCE" O="$BUILD" -j"$(nproc)" bzImage
sha256sum "$BUILD/arch/x86/boot/bzImage" "$BUILD/.config"
