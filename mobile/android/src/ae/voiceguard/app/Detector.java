package ae.voiceguard.app;

import ai.onnxruntime.*;
import java.nio.*;
import java.util.*;

/** The voice model: 4 seconds of sound in, one number out. Above FAKE it sounds AI-made, between the lines nobody can tell. */
final class Detector implements AutoCloseable {
    static final int RATE = 16000, PIECE = 64000, HOP = 32000;
    // Set on development clips for exactly this model file; build.sh stops if they differ from its lines.json.
    static final double UNSURE = -4.60172, FAKE = -0.67780;

    private final OrtEnvironment env = OrtEnvironment.getEnvironment();
    private final OrtSession session;
    private final FloatBuffer in = ByteBuffer.allocateDirect(PIECE * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();

    Detector(ByteBuffer model) throws OrtException {
        try (OrtSession.SessionOptions o = new OrtSession.SessionOptions()) {
            o.setIntraOpNumThreads(4); o.setInterOpNumThreads(1);
            session = env.createSession(model, o);
        }
    }

    /** One piece of exactly 4 seconds. The model levels the loudness itself. */
    synchronized double score(float[] piece) throws OrtException {
        if (piece.length != PIECE) throw new IllegalArgumentException("a piece is 4 s");
        in.clear(); in.put(piece); in.flip();
        try (OnnxTensor t = OnnxTensor.createTensor(env, in, new long[]{1, PIECE}); OrtSession.Result r = session.run(Collections.singletonMap("sound", t))) {
            return ((float[]) r.get(0).getValue())[0];
        }
    }

    /** Where the pieces of a recording start: every 2 seconds and at the end, at most 30 spread over the whole recording. The same as in the model's exams. */
    static int[] starts(int length) {
        if (length <= PIECE) return new int[]{0};
        int n = (length - PIECE) / HOP + 1, last = length - PIECE; boolean extra = (n - 1) * HOP != last; int all = n + (extra ? 1 : 0), k = Math.min(all, 30); int[] s = new int[k];
        for (int i = 0; i < k; i++) { int j = all <= 30 ? i : (int) ((double) i * (all - 1) / 29); s[i] = j < n ? j * HOP : last; }
        return s;
    }

    /** One piece out of a recording; a recording under 4 seconds is filled with silence behind it. */
    static float[] cut(float[] x, int from) { return Arrays.copyOf(Arrays.copyOfRange(x, from, Math.min(x.length, from + PIECE)), PIECE); }

    @Override public void close() throws OrtException { session.close(); }
}
