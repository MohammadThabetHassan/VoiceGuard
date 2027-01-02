package ae.voiceguard.app;

import android.content.Context;
import android.util.AtomicFile;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import org.json.*;

/** The results on this phone: when, what, how long and the answer. Never sound. */
final class History {
    static final int MOST = 200;
    static final class Item {
        long time; String source, name = "", level = "", kind = ""; int seconds, verdict, warned = -1; double score = Double.NaN;
        Track track() { return new Track(level, kind); }
    }

    private static AtomicFile file(Context c) { return new AtomicFile(new File(c.getFilesDir(), "results.json")); }

    static synchronized List<Item> all(Context c) {
        List<Item> l = new ArrayList<>();
        try {
            JSONArray a = new JSONArray(new String(file(c).readFully(), StandardCharsets.UTF_8));
            for (int i = 0; i < a.length(); i++) {
                JSONObject o = a.getJSONObject(i); Item t = new Item(); t.time = o.getLong("time"); t.source = o.getString("source"); t.name = o.optString("name"); t.seconds = o.getInt("seconds"); t.verdict = o.getInt("verdict"); t.warned = o.optInt("warned", -1); t.score = o.optDouble("score"); t.level = o.optString("level"); t.kind = o.optString("kind"); l.add(t);
            }
        } catch (FileNotFoundException none) { // nothing saved yet
        } catch (IOException | JSONException e) { android.util.Log.e("VoiceGuard", "results unreadable", e); }
        return l;
    }

    static Item find(Context c, long time) { for (Item t : all(c)) if (t.time == time) return t; return null; }
    static synchronized void add(Context c, Item t) { List<Item> l = all(c); l.add(0, t); save(c, l.size() > MOST ? l.subList(0, MOST) : l); }
    static synchronized void remove(Context c, long time) { List<Item> l = all(c); l.removeIf(t -> t.time == time); save(c, l); }
    static synchronized void clear(Context c) { file(c).delete(); }

    private static void save(Context c, List<Item> l) {
        AtomicFile f = file(c); FileOutputStream o = null;
        try {
            JSONArray a = new JSONArray();
            for (Item t : l) { JSONObject j = new JSONObject().put("time", t.time).put("source", t.source).put("name", t.name).put("seconds", t.seconds).put("verdict", t.verdict).put("warned", t.warned).put("level", t.level).put("kind", t.kind); if (!Double.isNaN(t.score)) j.put("score", t.score); a.put(j); }
            o = f.startWrite(); o.write(a.toString().getBytes(StandardCharsets.UTF_8)); f.finishWrite(o);
        } catch (IOException | JSONException e) { if (o != null) f.failWrite(o); android.util.Log.e("VoiceGuard", "result not saved", e); }
    }
}
