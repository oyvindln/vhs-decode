"""File loaders, ffmpeg/ldf readers and output pipes.

Originally split out of utils.py, which now only re-exports it.
"""

import logging
import shlex
import subprocess
import threading
import sys
import os

import numpy as np
from numba import njit


def _find_bundled_ffmpeg() -> bool:
    """Look for ffmpeg/ffprobe bundled alongside the executable.

    In PyInstaller --onefile/--onedir builds, binaries added via
    --add-binary are extracted to sys._MEIPASS.  In AppImage builds,
    they sit beside the interpreter in the AppDir.  In source/dev mode
    the executable directory is the repo root or venv bin.

    Returns True if bundled ffmpeg was found and added to PATH.
    """
    search_dirs: list[str] = []

    meipass = getattr(sys, "_MEIPASS", None)
    if isinstance(meipass, str) and meipass:
        search_dirs.append(meipass)
        search_dirs.append(os.path.join(meipass, "static_ffmpeg"))

    exec_dir = os.path.dirname(os.path.abspath(sys.executable))
    if exec_dir:
        search_dirs.append(exec_dir)
        search_dirs.append(os.path.join(exec_dir, "static_ffmpeg"))

    # AppImage sets APPDIR; bundled tools can be at the root, usr/bin,
    # or opt/ depending on how python-appimage places -x extra files.
    appdir = os.environ.get("APPDIR")
    if appdir:
        search_dirs.append(appdir)
        search_dirs.append(os.path.join(appdir, "usr", "bin"))
        search_dirs.append(os.path.join(appdir, "opt"))
        # python-appimage puts extra files relative to the AppDir root
        search_dirs.append(os.path.join(appdir, "opt", "python3.12", "bin"))

    ffmpeg_names = ("ffmpeg", "ffmpeg.exe")
    ffprobe_names = ("ffprobe", "ffprobe.exe")

    for directory in search_dirs:
        for name in ffmpeg_names:
            candidate = os.path.join(directory, name)
            if os.path.isfile(candidate):
                # Found bundled ffmpeg — add its directory to PATH so
                # subprocess calls find it, and skip the runtime download.
                abs_dir = os.path.abspath(directory)
                current_path = os.environ.get("PATH", "")
                if abs_dir not in current_path.split(os.pathsep):
                    os.environ["PATH"] = abs_dir + os.pathsep + current_path
                print(f"Using bundled ffmpeg from {abs_dir}")
                return True

    return False


# Try to make sure ffmpeg is available.
# Prefer bundled ffmpeg (shipped with the binary/AppImage) over
# static_ffmpeg.add_paths(), which downloads binaries at runtime.
# In a self-contained binary the download MUST NEVER happen — if
# bundled ffmpeg is missing, warn and continue rather than crash.
# NOTE: This needs to live here but not sure if we want to put this upstream or not.
if not _find_bundled_ffmpeg():
    # Detect bundled modes where downloads are not acceptable.
    _is_bundled = bool(getattr(sys, "_MEIPASS", None)) or bool(os.environ.get("APPDIR"))
    try:
        import static_ffmpeg
        if _is_bundled:
            # Self-contained binary without bundled ffmpeg — do NOT
            # attempt a runtime download (which can crash on read-only
            # mounts or in offline environments). Warn instead.
            print("WARN: bundled ffmpeg not found; decode may lack ffmpeg/ffprobe. Rebuild with ffmpeg bundled.")
        else:
            static_ffmpeg.add_paths(weak=True)  # adds static ffmpeg/ffprobe binaries to PATH
    except ImportError:
        pass
    except Exception as exc:
        # Never let a ffmpeg download/lock failure crash startup.
        print(f"WARN: could not make ffmpeg available via static_ffmpeg: {exc}")


# Try to make sure ffmpeg is available
# try:
#     import static_ffmpeg
    # weak: only download the static binaries when no ffmpeg is on PATH
#     static_ffmpeg.add_paths(weak=True)
# except ImportError:
#     pass

from .ldf_reader import packed_s16_bytes
from .profiling import profile


frequency_suffixes = [
    ("ghz", 1.0e9),
    ("mhz", 1.0e6),
    ("khz", 1.0e3),
    ("hz", 1.0),
    ("fsc", 315.0e6 / 88.0),
    ("fscpal", (283.75 * 15625) + 25),
]


def parse_frequency(string):
    """Parse an argument string, returning a float frequency in MHz."""
    multiplier = 1.0e6
    for suffix, mult in frequency_suffixes:
        if string.lower().endswith(suffix):
            multiplier = mult
            string = string[: -len(suffix)]
            break
    return (multiplier * float(string)) / 1.0e6


"""

For this part of the loader phase I found myself going to function objects that implement this
sample API:

```
infile: standard readable/seekable python binary file
sample: starting sample #
readlen: # of samples
```
Returns data if successful, or None or an upstream exception if not (including if not enough data
is available)
"""


def make_loader(filename, inputfreq=None, decode_threads=1):
    """Return an appropriate loader function object for filename.

    If inputfreq is specified, it gives the sample rate in MHz of the source
    file, and the loader will resample from that rate to 40 MHz. Any sample
    rate specified by the source file's metadata will be ignored, as some
    formats can't represent typical RF sample rates accurately.

    decode_threads is how many threads may decode a compressed (.ldf/FLAC)
    input; it does not affect the samples returned."""

    if inputfreq is not None:
        # We're resampling, so we have to use ffmpeg.

        if filename.endswith(".s16") or filename.endswith(".raw"):
            input_args = ["-f", "s16le"]
        elif filename.endswith(".r16") or filename.endswith(".u16") or filename.endswith(".tbc"):
            input_args = ["-f", "u16le"]
        elif filename.endswith(".rf"):
            input_args = ["-f", "f32le"]
        elif filename.endswith(".s8"):
            input_args = ["-f", "s8"]
        elif filename.endswith(".r8") or filename.endswith(".u8"):
            input_args = ["-f", "u8"]
        elif filename.endswith(".lds") or filename.endswith(".r30"):
            raise ValueError("File format not supported when resampling: " + filename)
        else:
            # Assume ffmpeg will recognise this format itself.
            input_args = []

        output_args = []

        if inputfreq != 40:
            # Use asetrate first to override the input file's sample rate.
            output_args = [
                "-filter:a",
                "asetrate=" + str(inputfreq * 1e6) + ",aresample=" + str(40e6),
            ]

        return LoadFFmpeg(input_args=input_args, output_args=output_args)

    elif filename.endswith(".lds"):
        return load_packed_data_4_40
    elif filename.endswith(".r30"):
        return load_packed_data_3_32
    elif filename.endswith(".rf"):
        return load_unpacked_data_float32
    elif filename.endswith(".s16") or filename.endswith(".raw"):
        # .raw is signed 16-bit, same as the resampling path above treats it
        return load_unpacked_data_s16
    elif filename.endswith(".r16") or filename.endswith(".u16"):
        return load_unpacked_data_u16
    elif filename.endswith(".s8"):
        return load_unpacked_data_s8
    elif filename.endswith(".r8") or filename.endswith(".u8"):
        return load_unpacked_data_u8
    elif (
        filename.endswith("raw.oga")
        or filename.endswith(".ldf")
        or filename.endswith(".wav")
        or filename.endswith(".flac")
        or filename.endswith(".vhs")
    ):
        return LoadLDF(filename, decode_threads=decode_threads)

    # Fallback to LoadFFmpeg for other formats (with stdin input)
    return LoadFFmpeg()


def load_unpacked_data(infile, sample, readlen, sampletype):
    # this is run for unpacked data:
    # 1 is for 8-bit cxadc data, 2 for 16bit DD, 3 for 16bit cxadc,
    # 4 for 32-bit float, 5 for signed 8-bit
    #
    # sampletype is not the sample width, so the two are mapped explicitly.
    samplelength = {1: 1, 2: 2, 3: 2, 4: 4, 5: 1}[sampletype]

    infile.seek(sample * samplelength, 0)
    inbuf = infile.read(readlen * samplelength)

    if sampletype == 4:
        indata = np.frombuffer(inbuf, "float32", len(inbuf) // 4) * 32768
    elif sampletype == 3:
        indata = np.frombuffer(inbuf, "uint16", len(inbuf) // 2)
    elif sampletype == 2:
        indata = np.frombuffer(inbuf, "int16", len(inbuf) // 2)
    elif sampletype == 5:
        # Scale up to the 16-bit range, so that a given .s8 file decodes
        # identically whether it reaches us through this loader or through
        # the ffmpeg path (which converts s8 to pcm_s16le the same way).
        indata = np.frombuffer(inbuf, "int8", len(inbuf)).astype(np.int16) * 256
    else:
        # NOTE(oln): Can probably use frombuffer for other variants too but
        # didn't have any samples to test with.
        indata = np.frombuffer(inbuf, "uint8", len(inbuf))

    if len(indata) < readlen:
        return None

    return indata


def samples_to_s16(data):
    """Convert loader output to signed 16-bit samples, as a new array.

    The .u8 and .u16 loaders return unsigned samples centred on 128 and
    32768; casting those straight to int16 wraps (u16) or leaves an 8-bit
    signal in the bottom of the range (u8).  Convert them the way ffmpeg's
    u8/u16le -> pcm_s16le conversion does, so a cut or test .ldf matches
    what the resampling path would have produced.  Float input (the .rf
    loader's, already scaled by 32768) is rounded and limited to the int16
    range as ffmpeg's f32 -> s16 conversion does
    (av_clip_int16(lrintf(x * 32768))): a full-scale +1.0 sample is 32768,
    which a plain cast wraps to -32768.  Signed integer input is cast
    unchanged.
    """
    data = np.asarray(data)
    if data.dtype == np.uint8:
        return ((data.astype(np.int16) - 128) * 256).astype(np.int16)
    if data.dtype == np.uint16:
        return (data.astype(np.int32) - 32768).astype(np.int16)
    if np.issubdtype(data.dtype, np.floating):
        return np.clip(np.rint(data), -32768, 32767).astype(np.int16)
    return data.astype(np.int16)


def load_unpacked_data_u8(infile, sample, readlen):
    return load_unpacked_data(infile, sample, readlen, 1)


def load_unpacked_data_s8(infile, sample, readlen):
    return load_unpacked_data(infile, sample, readlen, 5)


def load_unpacked_data_s16(infile, sample, readlen):
    return load_unpacked_data(infile, sample, readlen, 2)


def load_unpacked_data_u16(infile, sample, readlen):
    return load_unpacked_data(infile, sample, readlen, 3)


def load_unpacked_data_float32(infile, sample, readlen):
    return load_unpacked_data(infile, sample, readlen, 4)


# This is for the .r30 format I did in ddpack/unpack.c.  Deprecated but I still have samples in it.
def load_packed_data_3_32(infile, sample, readlen):
    """Load data from packed .r30 format (3 x 10-bits in each 32-bit LE word).

    Returns the raw 10-bit values (0..1023) as int16, like the cxadc
    unsigned-raw loaders.  (The original version of this loader computed
    its byte count with the samples-per-byte ratio inverted and then
    compared a word count against that byte count, so it returned None
    for every read - .r30 input had never actually worked.)"""
    start = (sample // 3) * 4
    offset = sample % 3

    infile.seek(start)

    # 3 samples per 32-bit word; the first `offset` samples of the first
    # word are before the requested range
    words = (offset + readlen + 2) // 3
    inbuf = infile.read(words * 4)
    indata = np.frombuffer(inbuf, "<u4", len(inbuf) // 4)

    if len(indata) < words:
        # EOF
        return None

    unpacked = np.zeros(len(indata) * 3, dtype=np.int16)
    unpacked[0::3] = indata & 0x3FF
    unpacked[1::3] = (indata >> 10) & 0x3FF
    unpacked[2::3] = (indata >> 20) & 0x3FF

    return unpacked[offset : offset + readlen]


# The 10-bit samples from the Duplicator...
# """
# From Simon's code:

# // Original
# // 0: xxxx xx00 0000 0000
# // 1: xxxx xx11 1111 1111
# // 2: xxxx xx22 2222 2222
# // 3: xxxx xx33 3333 3333
# //
# // Packed:
# // 0: 0000 0000 0011 1111
# // 2: 1111 2222 2222 2233
# // 4: 3333 3333
# """

@njit(cache=True, nogil=True)
def unpack_data_4_40(indata, readlen, offset):
    """Inner unpacking function, split off to allow numba optimisation."""
    unpacked = np.zeros(readlen + 4, dtype=np.uint16)

    # Data needs to be in uint16 for the shift to do the right thing
    # Could've used dtype argument to right_shift but numba didn't like that.
    #
    indatai16 = indata.astype(np.uint16)

    unpacked[0::4] = ( indatai16[0::5] << 2)         | ((indata[1::5] >> 6) & 0x03)
    unpacked[1::4] = ((indatai16[1::5] & 0x3F) << 4) | ((indata[2::5] >> 4) & 0x0F)
    unpacked[2::4] = ((indatai16[2::5] & 0x0F) << 6) | ((indata[3::5] >> 2) & 0x3F)
    unpacked[3::4] = ((indatai16[3::5] & 0x03) << 8) | indata[4::5]

    # convert back to original DdD 16-bit format (signed 16-bit, left shifted)
    rv_unsigned = unpacked[offset : offset + readlen]
    rv_signed   = np.left_shift(rv_unsigned - 512, 6).astype(np.int16)

    return rv_signed


@profile
def load_packed_data_4_40(infile, sample, readlen):
    """Load data from packed DdD format (4 x 10-bits packed in 5 bytes)"""
    start = (sample // 4) * 5
    offset = sample % 4

    infile.seek(start)

    # Whole 5-byte groups only: unpack_data_4_40's strided views require
    # len(indata) to be a multiple of 5 (and its output a multiple of 4),
    # with one slack group so any offset/readlen combination fits.  The
    # previous byte count (readlen * 5 // 4 + 5) satisfied that only for
    # the block-multiple readlens the decoder happens to use, and demanded
    # bytes past EOF even when every requested sample was on disk, so a
    # read up to the exact end of a .lds file always failed.
    groups = (offset + readlen + 3) // 4 + 1
    needed = groups * 5

    inbuf = infile.read(needed)
    indata = np.frombuffer(inbuf, "uint8", (len(inbuf) // 5) * 5)

    if (len(indata) // 5) * 4 < offset + readlen:
        return None  # EOF: the requested samples are not all on disk

    if len(indata) < needed:
        # Only the slack group ran past EOF; pad it (the pad lands beyond
        # the requested range).
        indata = np.concatenate(
            [indata, np.zeros(needed - len(indata), dtype=np.uint8)]
        )

    return unpack_data_4_40(indata, groups * 4 - 4, offset)[:readlen]


class LoadFFmpeg:
    """Load samples from a wide variety of formats using ffmpeg.

    A read that runs out of samples returns None, as at end of input.
    `failed` tells the two apart afterwards: None when ffmpeg reached the
    end of its input and exited cleanly, otherwise a description of how it
    stopped.
    """

    # How long to wait for ffmpeg to exit once its output has ended (s)
    EXIT_TIMEOUT = 10

    def __init__(self, input_args=[], output_args=[]):
        self.input_args = input_args
        self.output_args = output_args

        # ffmpeg subprocess
        self.ffmpeg = None

        self.failed = None

        # The number of the next byte ffmpeg will return
        self.position = 0

        # Keep a buffer of recently-read data, to allow seeking backwards by
        # small amounts. The last byte returned by ffmpeg is at the end of
        # this buffer.
        self.rewind_size = 16 * 1024 * 1024
        self.rewind_buf = bytearray()

    def _close(self):
        if self.ffmpeg is not None:
            self.ffmpeg.kill()
            self.ffmpeg.wait()

    def __del__(self):
        self._close()

    def _read_data(self, count):
        """Read data as bytes from ffmpeg, append it to the rewind buffer, and
        return it. May return less than count bytes if EOF is reached."""

        data = self.ffmpeg.stdout.read(count)
        self.position += len(data)

        if len(data) < count:
            self._check_exit()

        self.rewind_buf += data
        if len(self.rewind_buf) > 2 * self.rewind_size:
            del self.rewind_buf[: len(self.rewind_buf) - self.rewind_size]

        return data

    def _check_exit(self):
        """ffmpeg's output has ended: record whether it ended cleanly."""
        if self.failed is not None:
            return
        try:
            code = self.ffmpeg.wait(timeout=self.EXIT_TIMEOUT)
        except subprocess.TimeoutExpired:
            self.failed = "ffmpeg stopped producing samples but did not exit"
            return
        if code != 0:
            self.failed = f"ffmpeg exited with status {code}"

    def read(self, infile, sample, readlen):
        sample_bytes = sample * 2
        readlen_bytes = readlen * 2

        if self.ffmpeg is None:
            command = ["ffmpeg", "-hide_banner", "-loglevel", "quiet"]
            command += self.input_args
            command += ["-i", "-"]
            command += self.output_args
            command += ["-c:a", "pcm_s16le", "-f", "s16le", "-"]
            self.ffmpeg = subprocess.Popen(
                command, stdin=infile, stdout=subprocess.PIPE
            )

        if sample_bytes < self.position:
            # Seeking backwards - use data from rewind_buf
            start = len(self.rewind_buf) - (self.position - sample_bytes)
            end = min(start + readlen_bytes, len(self.rewind_buf))
            if start < 0:
                raise IOError("Seeking too far backwards with ffmpeg")
            buf_data = bytes(self.rewind_buf[start:end])
            sample_bytes += len(buf_data)
            readlen_bytes -= len(buf_data)
        else:
            buf_data = b""

        while sample_bytes > self.position:
            # Seeking forwards - read and discard samples
            count = min(sample_bytes - self.position, self.rewind_size)
            data = self._read_data(count)
            if len(data) == 0:
                # EOF
                return None

        if readlen_bytes > 0:
            # Read some new data from ffmpeg
            read_data = self._read_data(readlen_bytes)
            if len(read_data) < readlen_bytes:
                # Short read - end of file
                return None
        else:
            read_data = b""

        data = buf_data + read_data
        assert len(data) == readlen * 2
        return np.frombuffer(data, "<i2")

    def __call__(self, infile, sample, readlen):
        return self.read(infile, sample, readlen)


class SampleRing:
    """Fixed-capacity byte ring between the FLAC decode thread and its reader.

    The producer appends decoded bytes at a write cursor; the consumer takes
    them in order at a read cursor and may seek backwards over the recent
    past.  Nothing moves as the buffer fills: a byte is copied in once and
    out once, where a growing `bytearray` re-seats the whole buffer every
    time it is extended near its cap.

    Capacity is `readahead + history`.  Holding the producer to `readahead`
    bytes ahead of the consumer is therefore the same condition as keeping
    the ring from overwriting itself, and it leaves `history` bytes behind
    the read cursor intact for a backward seek.

    Cursors are absolute byte counts since the ring was made, so they say
    where the consumer is in the run as well as where it is in the ring.
    """

    def __init__(self, readahead, history):
        self.readahead = int(readahead)
        self.history = int(history)
        self.capacity = self.readahead + self.history
        self._buf = bytearray(self.capacity)
        self._view = memoryview(self._buf)
        self.wpos = 0
        self.rpos = 0

    @property
    def available(self):
        """Bytes written but not yet read."""
        return self.wpos - self.rpos

    @property
    def writable(self):
        """Bytes the producer may write without overrunning the consumer."""
        return self.readahead - self.available

    @property
    def rewindable(self):
        """Bytes behind the read cursor that are still intact."""
        return min(self.rpos, self.capacity - self.available)

    def write(self, data):
        """Copy `data` in at the write cursor.  The caller must have checked
        `writable` first; writing more than that corrupts unread bytes."""
        n = len(data)
        if n > self.writable:
            raise ValueError("SampleRing.write of %d bytes over %d writable"
                             % (n, self.writable))
        start = self.wpos % self.capacity
        end = start + n
        if end <= self.capacity:
            self._view[start:end] = data
        else:
            split = self.capacity - start
            self._view[start:] = data[:split]
            self._view[: n - split] = data[split:]
        self.wpos += n

    def read_into(self, out):
        """Copy up to len(out) available bytes into `out`, advancing the read
        cursor.  Returns the number copied (short only when the ring is
        empty of unread bytes)."""
        n = min(len(out), self.available)
        if n:
            start = self.rpos % self.capacity
            end = start + n
            if end <= self.capacity:
                out[:n] = self._view[start:end]
            else:
                split = self.capacity - start
                out[:split] = self._view[start:]
                out[split:n] = self._view[: n - split]
            self.rpos += n
        return n

    def skip(self, count):
        """Advance the read cursor over `count` available bytes without
        copying them.  Returns the number skipped."""
        n = min(count, self.available)
        self.rpos += n
        return n

    def rewind(self, count):
        """Move the read cursor back over `count` retained bytes.  Returns
        the number moved, which is short if the history does not reach."""
        n = min(count, self.rewindable)
        self.rpos -= n
        return n


class LoadLDF:
    """Load samples from an .ldf file using PyAV (FFmpeg) for in-process FLAC decode.

    Uses a background thread to decode FLAC frames and fill a buffer.
    Eliminates the subprocess and pipe overhead of the previous design.

    ``decode_threads`` > 1 lets libavcodec decode FLAC frames on that many
    threads.  A single decode thread is what bounds a threaded decode: at
    ``-t 8`` it runs ~87% busy at half its standalone rate, and the field
    dispatcher spends most of its time waiting on it for raw samples.

    A FLAC decode error ends the input, as end of file does: reads past it
    return None.  `failed` tells the two apart afterwards: None at a clean
    end of file, otherwise a description of the error.
    """

    def __init__(self, filename, decode_threads=1):
        try:
            import av  # noqa: F401
        except ImportError:
            raise ImportError(
                "PyAV library required for .ldf/.flac files. Install with: pip install av"
            )

        self.filename = filename
        self.decode_threads = int(decode_threads)

        self.position = 0
        self.rewind_size = 2 * 1024 * 1024

        # Forward seeks farther than this (in bytes) restart the decoder with a
        # container seek instead of reading and discarding samples one by one.
        self.seek_threshold = 40 * 1024 * 1024

        # How far the decode thread may run ahead of the reader, to bound
        # memory use.  A single read larger than this cannot be served out of
        # the ring, so _ensure_readahead raises it (restarting the decoder) if
        # one ever arrives; at a field per read it never does.
        self._readahead = 64 * 1024 * 1024

        self._container = None
        self._ring = None
        self._cv = threading.Condition()
        self._eof = False
        self._reader_thread = None
        self._stop_event = None

        self.failed = None

    def _start_decoder(self, sample):
        """Start/reset the decoder so the next sample returned is `sample`."""
        import av

        self._stop_decoder()

        container = av.open(self.filename)
        try:
            stream = container.streams.audio[0]
            if self.decode_threads > 1:
                # libavcodec's FLAC frame threading.  Lossless, so the
                # samples are the same whatever the thread count.
                stream.thread_type = "FRAME"
                stream.codec_context.thread_count = self.decode_threads
            resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono")

            if sample > 0:
                # The FLAC stores RF samples 1:1 (labeled 40kHz, actually 40MHz).
                # frame.pts and seek offsets are in stream time_base (1/40000)
                # units, which equal the FLAC sample index = RF sample index.
                seek_sample = max(0, sample - stream.sample_rate)
                container.seek(seek_sample, stream=stream, any_frame=True)

            decode_iter = container.decode(audio=0)
        except Exception:
            container.close()
            raise

        # All per-run state (buffer, stop flag, container, decode iterator,
        # resampler) is captured here and passed to the reader thread, so a
        # reader left over from a previous decoder can never touch the current
        # run's state.  Once started, the reader thread OWNS the container and
        # is the only thing that closes it: closing it from another thread
        # while the reader is inside a libav demux call frees the AVIOContext
        # under it and segfaults (NULL URLContext in ffurl_seek2).
        ring = SampleRing(self._readahead, self.rewind_size)
        stop_event = threading.Event()
        with self._cv:
            self._ring = ring
            self._eof = False
        self._stop_event = stop_event
        self._container = container

        self.position = sample * 2

        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            args=(stop_event, ring, sample, container, decode_iter, resampler),
            daemon=True,
        )
        self._reader_thread.start()

    def _reader_loop(self, stop_event, ring, target_sample, container,
                     decode_iter, resampler):
        """Background thread: decode FLAC frames into `ring`.

        Discards any samples decoded before `target_sample` (the lead-in that
        results from seeking to a frame before the requested position).

        This thread owns `container` and closes it on the way out -- whether
        it stops on request, hits EOF, or errors."""
        try:
            skip_samples = None
            for frame in decode_iter:
                if stop_event.is_set():
                    return
                if frame is None:
                    continue

                if skip_samples is None:
                    # The first decoded frame tells us where decoding actually
                    # resumed after the seek, via its presentation timestamp.
                    if frame.pts is not None:
                        base_sample = frame.pts
                    else:
                        base_sample = target_sample
                    skip_samples = max(0, target_sample - base_sample)

                for rf in resampler.resample(frame):
                    if stop_event.is_set():
                        return
                    data = packed_s16_bytes(rf)

                    if skip_samples > 0:
                        skip_bytes = min(skip_samples * 2, len(data))
                        data = data[skip_bytes:]
                        skip_samples -= skip_bytes // 2
                        if not data:
                            continue

                    with self._cv:
                        # Backpressure: pause until the ring has room for this
                        # frame without overwriting bytes the reader has yet to
                        # take, or the recent past it may still seek back over.
                        while ring.writable < len(data) and not stop_event.is_set():
                            self._cv.wait()
                        if stop_event.is_set():
                            return
                        ring.write(data)
                        self._cv.notify_all()
        except Exception as error:
            # Ends the input like end of file, but logged, and recorded in
            # `failed` so the caller can report the output as incomplete
            # rather than finished.
            logging.getLogger("lddecode").error(
                "FLAC decode failed; treating as end of input", exc_info=True)
            with self._cv:
                if self._ring is ring and not stop_event.is_set():
                    self.failed = f"FLAC decode failed: {error!r}"
        finally:
            try:
                container.close()
            except Exception:
                pass
            with self._cv:
                if self._ring is ring:
                    # Still the current run; a stale thread from a superseded
                    # run must not inject EOF into its successor's state.
                    self._eof = True
                self._cv.notify_all()

    def _stop_decoder(self):
        if self._stop_event is not None:
            self._stop_event.set()

        thread = self._reader_thread
        if thread is not None and thread.is_alive():
            with self._cv:
                # Wake the reader if it is parked on backpressure.
                self._cv.notify_all()
            thread.join(timeout=2)
            # If the join timed out the reader is still inside a decode call;
            # it will close the container itself when that call returns.  Do
            # NOT close it here -- that is a use-after-close for the reader.

        self._reader_thread = None
        self._stop_event = None
        self._container = None

    def _consume(self, count, out=None):
        """Take `count` decoded bytes, blocking until they are there or the
        decoder reaches EOF (so a short return means EOF).  With `out` the
        bytes are copied into it, otherwise they are discarded; either way the
        ring keeps them behind the read cursor for a later backward seek.

        Returns the number of bytes taken."""
        with self._cv:
            while self._ring.available < count and not self._eof:
                self._cv.wait()
            if out is None:
                got = self._ring.skip(count)
            else:
                got = self._ring.read_into(out[:count])
            self._cv.notify_all()

        self.position += got
        return got

    def _ensure_readahead(self, count):
        """Make sure a single read of `count` bytes can be served.  The ring
        holds the decode thread `readahead` bytes ahead of the reader, so a
        larger read would wait for bytes the producer is not allowed to write.
        Raising the bound restarts the decoder, which at one field per read
        never happens."""
        if count <= self._readahead:
            return
        self._readahead = count + self.rewind_size
        if self._container is not None:
            self._start_decoder(self.position // 2)

    def _close(self):
        self._stop_decoder()

    def __del__(self):
        self._close()

    def read(self, infile, sample, readlen):
        sample_bytes = sample * 2
        readlen_bytes = readlen * 2
        self._ensure_readahead(readlen_bytes)

        # (Re)start the decoder if it isn't running, or if the target is far
        # enough ahead that seeking beats reading and discarding.
        if self._container is None or (sample_bytes - self.position) > self.seek_threshold:
            self._start_decoder(sample)

        if sample_bytes < self.position:
            # Seeking backwards - the ring keeps the recent past behind the
            # read cursor, so this is a cursor move if it reaches back far
            # enough, and a reseek if it does not.
            back = self.position - sample_bytes
            with self._cv:
                moved = self._ring.rewind(back)
                self._cv.notify_all()
            self.position -= moved
            if moved < back:
                self._start_decoder(sample)

        while sample_bytes > self.position:
            # Seeking forwards within range - decode and discard samples.
            count = min(sample_bytes - self.position, self.rewind_size)
            if self._consume(count) == 0:
                return None

        out = np.empty(readlen, "<i2")
        if readlen_bytes > 0:
            got = self._consume(readlen_bytes, out.view(np.uint8))
            if got < readlen_bytes:
                return None
        return out

    def __call__(self, infile, sample, readlen):
        return self.read(infile, sample, readlen)


def ffmpeg_command(outname: str, opts: str):
    """The ffmpeg argv that encodes s16le samples on stdin into outname.

    `opts` are extra output options as one shell-style string: split with
    shell quoting rules (so a quoted value may hold spaces, and runs of
    spaces separate nothing), but never run through a shell.
    """
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "quiet",
           "-f", "s16le", "-ar", "40k", "-ac", "1", "-i", "-"]
    if opts:
        cmd += shlex.split(opts)
    return [*cmd, outname]


def ffmpeg_pipe(outname: str, opts: str):
    process = subprocess.Popen(
        ffmpeg_command(outname, opts),
        stdin=subprocess.PIPE,
    )

    return process, process.stdin


def ldf_pipe(outname: str, compression_level: int = 6):
    return ffmpeg_pipe(outname, f"-acodec flac -f ogg -compression_level {compression_level}")
