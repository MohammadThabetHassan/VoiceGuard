package ae.voiceguard.app;

import ai.onnxruntime.OrtException;
import android.content.Context;
import android.content.res.AssetFileDescriptor;
import java.io.*;
import java.nio.channels.FileChannel;

final class Model {
    /** The model lies uncompressed in the app, so it is read in place and needs no second copy on the phone. */
    static Detector open(Context c) throws IOException, OrtException {
        try (AssetFileDescriptor f = c.getAssets().openFd("model.onnx"); FileInputStream i = new FileInputStream(f.getFileDescriptor())) {
            return new Detector(i.getChannel().map(FileChannel.MapMode.READ_ONLY, f.getStartOffset(), f.getLength()));
        }
    }
}
