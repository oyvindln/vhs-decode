"""The .tbc.json writer.

ld-decode dropped its JSON metadata output in favour of the .tbc.db
sqlite file. The tape and CVBS decoders still write JSON, so the pieces
that produced it live here: the capture-level structure
(build_json_base, formerly LDdecode.build_json), the per-field queue
(FieldInfoJson) and the background writer (JSONDumper).
"""

import itertools
import json
import os
import platform
import threading
import time
from queue import Queue

import numpy as np

_ATOMIC_REPLACE_MAX_RETRIES = 10
_ATOMIC_REPLACE_DELAY = 0.1  # 100 ms


def _atomic_replace_with_retry(src, dst):
    """os.replace() with retry for SMB share PermissionError (WinError 5)."""
    last_error = None
    for attempt in range(_ATOMIC_REPLACE_MAX_RETRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            # WinError 5 — "Access is denied" — is the SMB race condition.
            # Other PermissionErrors (e.g. actual ACL denial) will also
            # retry, but will exhaust retries quickly and re-raise.
            last_error = exc
            time.sleep(_ATOMIC_REPLACE_DELAY)
        except OSError as exc:
            # On Windows, WinError 5 surfaces as PermissionError (a subclass
            # of OSError).  Some SMB drivers report it as a plain OSError
            # with winerror 5, so catch that too.
            if getattr(exc, "winerror", None) == 5:
                last_error = exc
                time.sleep(_ATOMIC_REPLACE_DELAY)
            else:
                raise
    # All retries exhausted — re-raise the last error.
    raise last_error


class FieldInfoJson:
    """Field metadata as the decoder sees it, plus what the JSON still owes.

    Stands in for lddecode's FieldInfo, which only keeps the last few
    fields because upstream writes each one to the .tbc.db as it goes.
    The .tbc.json is rewritten whole, so this also queues every appended
    field until JSONDumper collects it with read().
    """

    def __init__(self, field_history_size=3):
        self._field_history_size = field_history_size
        # store previous field references in a ring buffer
        self._fieldinfo = np.empty(field_history_size, dtype=object)
        self._fieldinfo_unsent = []
        self._len = 0

    def __len__(self):
        return self._len

    # called like a normal python list, where -1 is the last element, -2 the one before that, etc.
    # using [0] is not allowed since this only stores the end of the list
    def __getitem__(self, key):
        assert key < 0, "Attempted to get a field that has not been written"
        assert key > -self._field_history_size, "Attempted to get a field that is not buffered"
        return self._fieldinfo[(self._len + key) % self._field_history_size]

    def read(self):
        unsent = self._fieldinfo_unsent
        self._fieldinfo_unsent = []
        return unsent

    def append(self, value):
        self._fieldinfo[self._len % self._field_history_size] = value
        self._fieldinfo_unsent.append(value)
        self._len += 1


class JSONDumper:
    def __init__(self, ldd, outname):
        # Use a thread instead of a subprocess to avoid macOS multiprocessing
        # spawn issues (forking after threads are started is unsafe on macOS,
        # and spawn re-runs the entry point causing argparse errors).
        self._queue = Queue()
        self._writing = threading.Event()
        self._build_json = ldd.build_json
        self._get_field_info = ldd.fieldinfo.read

        self._outname = outname
        self._dumper = threading.Thread(
            target=JSONDumper._consume,
            args=(self._queue, self._writing, self._outname, ldd.verboseVITS),
            name="lddecode-json-dumper",
            daemon=True,
        )
        self._dumper.start()

    def write(self):
        if not self._writing.is_set():
            self._enqueue()

    def close(self):
        self._enqueue()
        self._queue.put(None)  # sentinel to stop the consumer
        self._dumper.join()

    def _enqueue(self):
        """Queue a snapshot for the writer thread, if there is one to take.

        build_json() returns None until a valid field has been decoded, so a
        decode that ends without ever getting one -- the source frequency not
        matching the file, say -- has no metadata to write. Passing that None
        on would kill the writer thread with an AttributeError and leave a
        truncated .tbc.json.tmp behind, burying the "Completed without
        handling any frames" message the main thread prints just before this.

        Nothing is dropped by returning early: field info is only drained once
        there is a JSON body to attach it to, and with no valid field there is
        no field info to drain.
        """
        json_data = self._build_json()
        if json_data is None:
            return

        self._queue.put((json_data, self._get_field_info()))

    @staticmethod
    def _consume(queue, ready, outname, verboseVITS):
        # Signal handling is intentionally omitted here: signal handlers can
        # only be set from the main thread in Python. The main thread already
        # ignores SIGINT during LDdecode setup, so this thread is unaffected.

        indent = 4 if verboseVITS else None
        linebreak = '\n' if verboseVITS else ''
        separators = None if verboseVITS else (',', ':')
        separator = ',' + linebreak
        field_info = []

        while True:
            try:
                item = queue.get()
                if item is None:
                    break

                jsondict, next_field_info = item
                ready.set()
            except (InterruptedError, KeyboardInterrupt):
                break

            # json serialize each field info object to a string
            serialized_field_info = []
            for field in next_field_info:
                serialized_field_info.append(
                    json.dumps(
                        field,
                        allow_nan=False,
                        indent=indent,
                        separators=separators
                    )
                )

            field_info.append(serialized_field_info)

            f = open(outname + ".tbc.json.tmp", "w")
            f.write('{'+linebreak)
            # write the field metadata
            for (k, v) in jsondict.items():
                json.dump(k, f, allow_nan=False, indent=indent, separators=separators)
                f.write(':')
                json.dump(v, f, allow_nan=False, indent=indent, separators=separators)
                f.write(separator)

            # Write the field info
            f.write('"fields":['+linebreak)
            for i, field in enumerate(itertools.chain.from_iterable(field_info)):
                if i != 0:
                    f.write(separator)

                f.write(field)
            f.write(linebreak+']'+linebreak+'}')

            f.write('\n')
            f.close()
            _atomic_replace_with_retry(outname + ".tbc.json.tmp", outname + ".tbc.json")

            ready.clear()


def build_json_base(decoder):
    """Build the capture-level part of the .tbc.json for a decoder.

    Returns None until a valid field has been decoded.
    """
    # A negative analog_audio is a multiple of the HSYNC frequency; report
    # the resolved nominal rate in hz so downstream tools see the real value.
    if decoder.analog_audio < 0:
        audio_sample_rate = (1000000 / decoder.rf.SysParams["line_period"]) * -decoder.analog_audio
    else:
        audio_sample_rate = decoder.analog_audio

    pcmAudioParameters = {
        "bits": 16,
        "isLittleEndian": True,
        "isSigned": True,
        "sampleRate": audio_sample_rate,
    }

    jout = {}

    jout["pcmAudioParameters"] = pcmAudioParameters

    vp = {}

    vp["numberOfSequentialFields"] = len(decoder.fieldinfo)
    vp["osInfo"] = f'{platform.system()}:{platform.release()}:{platform.version()}'

    # get the first valid field in the stack if any
    for f in decoder.fieldstack:
        if f:
            break

    if not f:
        return None

    vp["version"] = decoder.version

    git_branch = ""
    git_commit = ""
    if isinstance(decoder.version, str) and decoder.version:
        if ":" in decoder.version:
            parts = decoder.version.split(":")
            if len(parts) >= 2:
                git_branch = parts[0]
                git_commit = parts[1]
        elif "/" in decoder.version and decoder.version.count("/") == 1:
            git_branch, git_commit = decoder.version.split("/", 1)
        elif "+git." in decoder.version:
            after = decoder.version.split("+git.", 1)[1]
            git_commit = after.split(".", 1)[0]
            git_branch = "release"

    if git_branch:
        vp["gitBranch"] = git_branch
    if git_commit:
        vp["gitCommit"] = git_commit

    vp["system"] = f.rf.system

    vp["fieldWidth"] = f.rf.SysParams["outlinelen"]
    vp["sampleRate"] = f.rf.SysParams["outfreq"] * 1000000

    vp["black16bIre"]    = float(f.hz_to_output(f.rf.iretohz(decoder.blackIRE)))
    vp["white16bIre"]    = float(f.hz_to_output(f.rf.iretohz(100)))
    vp["blanking16bIre"] = float(f.hz_to_output(f.rf.iretohz(0)))

    vp["fieldHeight"] = f.outlinecount

    # current burst adjustment as of 2/27/19, update when #158 is fixed!
    badj = -1.4
    spu = f.rf.SysParams["outfreq"]
    vp["colourBurstStart"] = int(np.round(
        (f.rf.SysParams["colorBurstUS"][0] * spu) + badj
    ))
    vp["colourBurstEnd"] = int(np.round(
        (f.rf.SysParams["colorBurstUS"][1] * spu) + badj
    ))
    vp["activeVideoStart"] = int(np.round(
        (f.rf.SysParams["activeVideoUS"][0] * spu) + badj
    ))
    vp["activeVideoEnd"] = int(np.round(
        (f.rf.SysParams["activeVideoUS"][1] * spu) + badj
    ))

    jout["videoParameters"] = vp

    return jout
