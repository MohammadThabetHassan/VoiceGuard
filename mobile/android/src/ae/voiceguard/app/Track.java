package ae.voiceguard.app;

/** What the strip on the screen shows, a quarter of a second per bar: how loud it was (0 to 9) and what it sounded like. No sound can be made from it. */
final class Track {
    static final int PER_SECOND = 4;
    static final char QUIET = '-', WAIT = '.', HUMAN = 'h', UNSURE = 'u', AI = 'a';
    private final StringBuilder level = new StringBuilder(), kind = new StringBuilder();

    Track() {}
    Track(String l, String k) { int n = Math.min(l.length(), k.length()); level.append(l, 0, n); kind.append(k, 0, n); }

    static char kind(double score, double red) { return score > red ? AI : score > Detector.UNSURE ? UNSURE : HUMAN; }

    synchronized void add(double db) { level.append((char) ('0' + Math.max(0, Math.min(9, Math.round((db + 64) / 3.7))))); kind.append(WAIT); }
    /** The newest bars get the answer of the piece they were in. */
    synchronized void mark(int bars, char k) { for (int i = Math.max(0, kind.length() - bars); i < kind.length(); i++) kind.setCharAt(i, k); }
    synchronized void set(int i, char k) { if (i >= 0 && i < kind.length()) kind.setCharAt(i, k); }
    synchronized int size() { return level.length(); }
    synchronized String levels() { return level.toString(); }
    synchronized String kinds() { return kind.toString(); }

    /** At most n bars: each keeps the loudest moment and the most worrying answer of the bars it stands for. */
    synchronized Track squeeze(int n) {
        int m = level.length(); if (m <= n) return new Track(level.toString(), kind.toString());
        StringBuilder l = new StringBuilder(), k = new StringBuilder(); String order = "-.hua";
        for (int i = 0; i < n; i++) {
            char a = '0', b = QUIET;
            for (int j = i * m / n; j < (i + 1) * m / n; j++) { a = (char) Math.max(a, level.charAt(j)); if (order.indexOf(kind.charAt(j)) > order.indexOf(b)) b = kind.charAt(j); }
            l.append(a); k.append(b);
        }
        return new Track(l.toString(), k.toString());
    }
}
