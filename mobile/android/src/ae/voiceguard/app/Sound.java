package ae.voiceguard.app;

import android.media.*;
import java.io.IOException;
import java.nio.*;

/** Opens a voice note, an audio file or the sound of a video as 16 kHz mono, in memory only. */
final class Sound {
    static final int LONGEST = 600; // seconds
    interface Source { void open(MediaExtractor e) throws IOException; }

    static float[] read(Source s) throws IOException {
        MediaExtractor e = new MediaExtractor(); MediaCodec c = null;
        try {
            s.open(e); MediaFormat f = null;
            for (int i = 0; i < e.getTrackCount() && f == null; i++) if (e.getTrackFormat(i).getString(MediaFormat.KEY_MIME).startsWith("audio/")) { f = e.getTrackFormat(i); e.selectTrack(i); }
            if (f == null) throw new IOException("no sound in this file");
            c = MediaCodec.createDecoderByType(f.getString(MediaFormat.KEY_MIME)); c.configure(f, null, null, 0); c.start();
            MediaCodec.BufferInfo b = new MediaCodec.BufferInfo(); Resampler r = null; int channels = 1, rate = 0; boolean fed = false, real = false; long samples = 0; float[] x = new float[0];
            while (true) {
                int i = fed ? -1 : c.dequeueInputBuffer(5000);
                if (i >= 0) { int n = e.readSampleData(c.getInputBuffer(i), 0); if (n < 0) { c.queueInputBuffer(i, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM); fed = true; } else { c.queueInputBuffer(i, 0, n, e.getSampleTime(), 0); e.advance(); } }
                int k = c.dequeueOutputBuffer(b, 5000); if (k < 0) continue;
                MediaFormat g = c.getOutputFormat(k); int q = g.getInteger(MediaFormat.KEY_SAMPLE_RATE); channels = g.getInteger(MediaFormat.KEY_CHANNEL_COUNT); real = g.getInteger(MediaFormat.KEY_PCM_ENCODING, AudioFormat.ENCODING_PCM_16BIT) == AudioFormat.ENCODING_PCM_FLOAT;
                if (r == null) { rate = q; r = new Resampler(rate); } else if (q != rate) throw new IOException("the sample rate changes inside the file");
                ByteBuffer d = c.getOutputBuffer(k).order(ByteOrder.nativeOrder()); d.position(b.offset).limit(b.offset + b.size); int m = b.size / (real ? 4 : 2) / channels; if (x.length < m) x = new float[m];
                for (int j = 0; j < m; j++) { float v = 0; for (int h = 0; h < channels; h++) v += real ? d.getFloat() : d.getShort() / 32768f; x[j] = v / channels; }
                r.push(x, m); samples += m; c.releaseOutputBuffer(k, false);
                if ((b.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0 || samples > (long) LONGEST * rate) return r.finish();
            }
        } catch (IllegalArgumentException | IllegalStateException x) { throw new IOException("cannot decode", x);
        } finally { if (c != null) c.release(); e.release(); }
    }
}
