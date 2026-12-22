import numpy as np
from helpers import dominant_freq, silence, speechlike, tone

from accentbridge.dsp import RingBuffer, StreamResampler, peak_db
from accentbridge.vad import UtteranceSegmenter

SR = 16000


def test_ring_wraparound_and_padding():
    r = RingBuffer(10)
    r.write(np.arange(7, dtype=np.float32))
    assert list(r.read(4)) == [0, 1, 2, 3]
    r.write(np.arange(7, 12, dtype=np.float32))  # wraps
    assert list(r.read(8)) == [4, 5, 6, 7, 8, 9, 10, 11]
    assert list(r.read(3)) == [0, 0, 0]  # underrun is zero padded
    assert len(r) == 0


def test_ring_overflow_drops_oldest():
    r = RingBuffer(5)
    r.write(np.arange(8, dtype=np.float32))
    assert r.dropped == 3
    assert list(r.read(5)) == [3, 4, 5, 6, 7]
    r.write(np.arange(3, dtype=np.float32))
    r.write(np.arange(10, 14, dtype=np.float32))
    assert r.dropped == 3 + 2
    assert list(r.read(5)) == [2, 10, 11, 12, 13]
    r.write(np.ones(3, dtype=np.float32))
    r.clear()
    assert len(r) == 0


def test_resampler_length_and_pitch_chunked():
    rs = StreamResampler(48000, 16000)
    x = tone(440, 1.0, 48000)
    y = np.concatenate([rs.process(x[i:i + 960]) for i in range(0, len(x), 960)])
    # soxr's HQ filter holds back ~21 ms (about 340 samples at 16 kHz) until more audio arrives
    assert 15000 < len(y) <= 16000
    assert abs(dominant_freq(y[2000:12000], 16000) - 440) < 10


def test_resampler_noop_when_equal():
    x = tone(300, 0.1, 16000)
    assert np.array_equal(StreamResampler(16000, 16000).process(x), x)


def test_peak_db():
    assert abs(peak_db(np.array([0.5])) - (-6.02)) < 0.05
    assert peak_db(np.zeros(4)) <= -90


def _timeline(*parts):
    return np.concatenate(parts)


def test_segmenter_two_utterances():
    x = _timeline(silence(0.5), speechlike(1.0), silence(0.8, seed=2),
                  speechlike(0.5), silence(0.8, seed=3))
    seg = UtteranceSegmenter(SR)
    utts = seg.push(x) + seg.flush()
    assert len(utts) == 2
    assert 1.0 < len(utts[0]) / SR < 1.7     # speech + pre-roll + hangover
    assert 0.5 < len(utts[1]) / SR < 1.2


def test_segmenter_ignores_clicks():
    x = _timeline(silence(0.5), speechlike(0.05), silence(1.0, seed=2))
    seg = UtteranceSegmenter(SR)
    assert seg.push(x) + seg.flush() == []


def test_segmenter_chunking_independent():
    x = _timeline(silence(0.5), speechlike(1.0), silence(0.8, seed=2), speechlike(0.6), silence(0.8, seed=3))
    seg = UtteranceSegmenter(SR)
    out = []
    for i in range(0, len(x), 137):  # awkward chunk size
        out += seg.push(x[i:i + 137])
    out += seg.flush()
    assert len(out) == 2


def test_segmenter_splits_long_speech():
    seg = UtteranceSegmenter(SR, max_utt_s=2.0)
    utts = seg.push(_timeline(silence(0.3), speechlike(5.0), silence(0.8, seed=2))) + seg.flush()
    assert len(utts) >= 2
    assert all(len(u) / SR <= 2.1 for u in utts)


def test_segmenter_flush_returns_open_utterance():
    seg = UtteranceSegmenter(SR)
    assert seg.push(_timeline(silence(0.5), speechlike(1.0))) == []  # still talking
    flushed = seg.flush()
    assert len(flushed) == 1
