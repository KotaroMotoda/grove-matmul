"""Send signed INT8 matrices to GROVE and recover every INT32 score."""
import argparse
import hashlib
import struct
import time
from functools import reduce
from operator import xor


def frame(x, w):
    """Contiguous row-major bytes. x is [N,4,16], w is [16,8]."""
    if len(x) % 64 or not 64 <= len(x) <= 64000 or len(w) != 128:
        raise ValueError("need 1..1000 matrices and 128 weights")
    body = struct.pack("<H", len(x) // 64) + w + x
    return b"GROV" + body + bytes([reduce(xor, body)])


def identify(header):
    if header == b"GRY1":
        return "RISC-V + stream64", 50
    engines = {b"GA1": "direct", b"GD1": "dataflow", b"GS1": "systolic", b"GL1": "lanes",
               b"GP1": "buffered", b"GW1": "wide"}
    if len(header) != 4 or header[:3] not in engines or header[3] not in (50, 75, 90, 100):
        raise IOError("unknown GROVE image or clock")
    return engines[header[:3]], header[3]


def multiply(port, x, w, *, details=None, diagnostic=False):
    data = frame(x, w)
    size = 7 + 2 * len(x)
    start = time.perf_counter_ns()
    if port.write(data) != len(data):
        raise IOError("short write")
    first = port.read(1)
    if first == b"\x15":
        raise IOError("board rejected request")
    response = first + port.read(size - 1) if first else b""
    elapsed = time.perf_counter_ns() - start
    if len(response) != size:
        raise TimeoutError(f"received {len(response)}/{size} bytes")
    if reduce(xor, response[4:]):
        raise IOError("bad reply header or checksum")
    engine, mhz = identify(response[:4])
    if engine == "dataflow" and mhz == 100 and not diagnostic:
        raise IOError("Known failing 100 MHz dataflow image. Use buffered-100 or dataflow-90.")
    if details is not None:
        if details and details != dict(engine=engine, clock_mhz=mhz):
            raise IOError("board changed during measurement")
        details.update(engine=engine, clock_mhz=mhz)
    cycles, = struct.unpack_from("<H", response, 4)
    return response[6:-1], cycles, elapsed


def samples(start, count):
    # Identical to bench.samples, without NumPy on the lab host.
    a = ((i * 1664525 + 1013904223) & 0xffffffff
         for i in range(start, start + count))
    return bytes(((((v ^ (v >> 16)) * 2246822519 >> 28) & 15) - 8) & 255 for v in a)


def reference(x, w):
    a, b = memoryview(x).cast('b'), memoryview(w).cast('b')
    return b''.join(struct.pack("<i", sum(v * z for v, z in zip(a[i:i+16], b[j::8])))
                    for i in range(0, len(x), 16) for j in range(8))


def main():
    import serial
    parser = argparse.ArgumentParser()
    parser.add_argument('port')
    parser.add_argument('-n', type=int, default=1)
    parser.add_argument('--first', type=int, help='replace X[0,0]')
    parser.add_argument('--weight', type=int, help='replace W[0,0]')
    parser.add_argument('--extreme', action='store_true', help='check signed limits')
    parser.add_argument('--repeat', type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.n <= 1000 or args.repeat < 1:
        parser.error("need 1..1000 matrices and at least one trial")
    x = samples(0, args.n * 64)
    w = samples(0x80000000, 128)
    if args.extreme:
        x, w = b'\x80' * len(x), b'\x80\x7f' * 64
    if args.first is not None:
        x = struct.pack('b', args.first) + x[1:]
    if args.weight is not None:
        w = struct.pack('b', args.weight) + w[1:]
    expected = reference(x, w)
    print(f"N={args.n} X[0,0]={memoryview(x).cast('b')[0]} W[0,0]={memoryview(w).cast('b')[0]}")
    with serial.Serial(args.port, 1000000, timeout=5, write_timeout=5) as port:
        port.reset_input_buffer()
        info = {}
        for _ in range(args.repeat):
            y, cycles, ns = multiply(port, x, w, details=info)
            if y != expected:
                i = next(i for i, (v, z) in enumerate(zip(y, expected)) if v != z) // 4
                raise ValueError(f"mismatch at output {i}: {y[4*i:4*i+4].hex()} expected {expected[4*i:4*i+4].hex()}")
            print(f"PASS {len(y)//4} scores | {cycles} cycles = {cycles/info['clock_mhz']:.2f} us | {info['engine']} @ {info['clock_mhz']} MHz | round trip {ns/1e6:.3f} ms")
    print('Y[0] =', *struct.unpack_from('<8i', y))
    print('SHA256', hashlib.sha256(y).hexdigest())


if __name__ == '__main__':
    main()
