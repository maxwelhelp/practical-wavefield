"""Extract selected Open Guided Waves ZIP members over verified HTTP ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import struct
import zipfile
import zlib
from urllib.request import Request, urlopen

ARCHIVES = {'healthy': 15129185, 'D04': 15117569, 'D12': 15122537}


class RemoteZip(io.RawIOBase):
    def __init__(self, file_id):
        self.url = f'https://ndownloader.figshare.com/files/{file_id}'
        self.position = 0
        with self.fetch('-65557') as response:
            self.size = int(response.headers['Content-Range'].split('/')[-1])
            self.tail = response.read()

    def fetch(self, span):
        response = urlopen(Request(self.url, headers={'Range': f'bytes={span}'}), timeout=55)
        if response.status != 206:
            response.close()
            raise OSError(f'HTTP {response.status}, expected byte range')
        return response

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def range(self, start, size):
        if start >= self.size - len(self.tail):
            return self.tail[start - self.size + len(self.tail):][:size]
        with self.fetch(f'{start}-{start + size - 1}') as response:
            raw = response.read()
            if len(raw) != size or not response.headers['Content-Range'].startswith(f'bytes {start}-'):
                raise OSError(f'Invalid range at {start} of size {size}')
        return raw

    def read(self, length=-1):
        length = self.size - self.position if length < 0 else min(length, self.size - self.position)
        if length <= 0:
            return b''
        data = self.range(self.position, length)
        self.position += len(data)
        return data


def extract_member(remote, member, output):
    # Most members fit one range including the local ZIP64 header.
    length = min(member.compress_size + 512, remote.size - member.header_offset)
    packet = remote.range(member.header_offset, length)
    name_size, extra_size = struct.unpack_from('<HH', packet, 26)
    start = 30 + name_size + extra_size
    end = start + member.compress_size
    raw = packet[start:end] if end <= length else remote.range(member.header_offset + start, member.compress_size)
    if member.compress_type == zipfile.ZIP_DEFLATED:
        raw = zlib.decompress(raw, -15)
    elif member.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f'Unsupported compression for {member.filename}')
    if len(raw) != member.file_size or zlib.crc32(raw) != member.CRC:
        raise OSError(f'CRC check failed for {member.filename}')
    partial = output.with_suffix('.part')
    partial.write_bytes(raw)
    partial.replace(output)


def acquire(root, condition, file_id, stride, frequency):
    remote = RemoteZip(file_id)
    with zipfile.ZipFile(remote) as archive:
        members = sorted((m for m in archive.infolist() if m.filename.endswith(f'/pc_f{frequency}kHz.h5')),
                         key=lambda m: m.filename)
    folder = root / condition
    folder.mkdir(parents=True, exist_ok=True)
    members = members[::stride]

    def fetch(member):
        filename = folder / (member.filename.split('/')[-2] + '.h5')
        if filename.exists() and filename.stat().st_size == member.file_size:
            return
        for attempt in range(3):
            try:
                extract_member(remote, member, filename)
                return
            except OSError:
                if attempt == 2:
                    raise

    with ThreadPoolExecutor(max_workers=5) as pool:
        for count, _ in enumerate(pool.map(fetch, members), 1):
            if count % 8 == 0 or count == len(members):
                print(condition, count, len(members), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/wave_jepa/data/ogw'))
    parser.add_argument('--stride', type=int, default=6)
    parser.add_argument('--disjoint-damage', action='store_true')
    parser.add_argument('--frequency', type=int, default=100)
    args = parser.parse_args()
    sources = (dict(healthy=15129185, D16=15130364, D24=15130196) if args.disjoint_damage else ARCHIVES)
    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        tasks = [pool.submit(acquire, args.root, condition, file_id, args.stride, args.frequency)
                 for condition, file_id in sources.items()]
        for task in tasks:
            task.result()


if __name__ == '__main__':
    main()
