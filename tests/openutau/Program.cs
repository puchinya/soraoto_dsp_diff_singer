// Renders a score with OpenUtau's own code: phonemizer, "load rendered pitch", variance, acoustic model and vocoder.
// Arguments: <folder with the singer's folder> <score.json> <output prefix>
using System.Reflection;
using System.Text.Json;
using OpenUtau.Api;
using OpenUtau.Core;
using OpenUtau.Core.DiffSinger;
using OpenUtau.Core.Doc;
using OpenUtau.Core.Format;
using OpenUtau.Core.Pipeline;
using OpenUtau.Core.Render;
using OpenUtau.Core.Ustx;
using OpenUtau.Core.Util;
using OpenUtau.Core.WorkGraph;
using Serilog;

var (singers, scorePath, output) = (args[0], args[1], args[2]);
var score = JsonSerializer.Deserialize<Score>(File.ReadAllText(scorePath), new JsonSerializerOptions(JsonSerializerDefaults.Web))!;

System.Text.Encoding.RegisterProvider(System.Text.CodePagesEncodingProvider.Instance); // As in OpenUtau's Program.cs.
Log.Logger = new LoggerConfiguration().MinimumLevel.Warning().WriteTo.Sink(new ToConsole()).CreateLogger();
Preferences.Default.OnnxRunner = "CPU";
Preferences.Default.DiffSingerTensorCache = false;
Preferences.Default.DiffSingerSteps = 20;
Preferences.Default.DiffSingerDepth = 1.0;
Preferences.Default.AdditionalSingerPath = singers;
SingerManager.Inst.SearchAllSingers();
var singer = (DiffSingerSinger)SingerManager.Inst.Singers.Values.First(s => s.SingerType == USingerType.DiffSinger);
singer.EnsureLoaded();
if (!singer.Loaded) throw new Exception($"The singer was not loaded: {string.Join("; ", singer.Errors)}");

if (singer.dsConfig.sample_rate != 44100 || singer.dsConfig.hop_size != 512 || !singer.HasPitchPredictor || !singer.HasVariancePredictor)
    throw new Exception("The comparison needs a voicebank of 44.1 kHz and hop size 512, with a pitch and a variance model.");

var project = new UProject();
Ustx.AddDefaultExpressions(project);
project.RegisterExpression(new UExpressionDescriptor("velocity (curve)", "velc", 0, 200, 100) { type = UExpressionType.Curve });
project.tempos[0].bpm = score.Bpm;
project.timeAxis.BuildSegments(project);
var renderer = new DiffSingerRenderer();
var track = project.tracks[0];
track.Singer = singer;
track.RendererSettings.Renderer = renderer;
var part = new UVoicePart { trackNo = 0, position = 0 };
project.parts.Add(part);
foreach (var n in score.Notes) {
    var note = project.CreateNote(); // As the app, with the default portamento.
    (note.position, note.duration, note.tone, note.lyric) = (n.Position, n.Duration, n.Tone, n.Lyric);
    part.notes.Add(note);
}

foreach (var (name, value) in score.Curves ?? []) {
    var curve = new UCurve(project.expressions[name]);
    curve.xs.AddRange([0, part.notes.Max!.End + 1920]);
    curve.ys.AddRange([value, value]);
    part.curves.Add(curve);
}

var pipeline = typeof(DocValidationPipeline);
object? Call(string name, params object?[] with) =>
    pipeline.GetMethod(name, BindingFlags.Static | BindingFlags.NonPublic)!.Invoke(null, with);
(ProjectDoc, TrackDoc, VoicePartDoc, PartNoteLayout) Convert() {
    var doc = MutableProjectBridge.FromMutable(project);
    doc.TryGetVoicePart(part.Id, out var partDoc);
    return (doc, doc.Tracks[0], partDoc!, PartNoteLayout.Build(partDoc!, doc.TimeAxis, SingerSnapshot.FromSinger(singer)));
}

RawPhonemeEntry[] raw;
{
    var (doc, trackDoc, partDoc, layout) = Convert();
    var request = (PhonemizerRequest)Call("BuildPhonemizerRequest", doc, trackDoc, partDoc, layout, singer)!;
    var phonemizer = (Phonemizer)Activator.CreateInstance(typeof(DiffSingerRenderer).Assembly.GetType(score.Phonemizer)!)!;
    request.resolveTrackPhonemizer = () => phonemizer;
    var response = PhonemizeWorkUnit.Shared.RunAsync(request).AsTask().Result;
    raw = response.phonemes.SelectMany((list, i) => list.Select((p, j) => new RawPhonemeEntry {
        NoteId = partDoc.Notes[response.noteIndexes[i]].Id, PhonemeIndex = p.index ?? j, RawPosition = p.position,
        RawPhoneme = p.phoneme ?? "", ErrorException = p.error,
    })).ToArray();
    foreach (var error in raw.Where(r => r.ErrorException != null)) throw error.ErrorException!;
}

RenderPhrase[] Phrases() {
    var (doc, trackDoc, partDoc, layout) = Convert();
    var phonemes = DocValidationPipeline.ValidatePhonemes(doc, trackDoc, partDoc, layout, singer, raw);
    return PhraseSource.FromDoc(doc, trackDoc, partDoc, layout, phonemes, 0, singerOverride: singer, rendererOverride: renderer)!.BuildPhrases();
}

// As LoadRenderedPitch in NoteBatchEdits.cs: the predicted pitch becomes the "pitd" curve, in whole cents.
var pitches = new List<object>();
{
    var curve = new UCurve(project.expressions[Ustx.PITD]);
    foreach (var phrase in Phrases()) {
        var result = renderer.LoadRenderedPitch(phrase);
        pitches.Add(new {
            ms = result.ticks.Select(t => project.timeAxis.TickPosToMsPos(phrase.position + t)), tones = result.tones,
        });
        int? lastX = null, lastY = null;
        for (int i = 0; i < result.tones.Length; i++) {
            if (result.tones[i] < 0) continue;
            int x = phrase.position - part.position + (int)result.ticks[i];
            if (result.ticks[i] < 0 && !(i + 1 < result.ticks.Length && result.ticks[i + 1] > 0)) continue;
            if (x >= phrase.position + phrase.duration) i = result.tones.Length - 1;
            int at = Math.Clamp((x - (phrase.position - part.position - phrase.leading)) / 5, 0, phrase.pitches.Length - 1);
            int y = (int)(result.tones[i] * 100 - phrase.pitchesBeforeDeviation[at]);
            var range = project.expressions[Ustx.PITD];
            if (y > range.min) curve.Set(x, (int)Math.Min(y, range.max), lastX ?? x, (int)Math.Clamp(lastY ?? y, range.min, range.max));
            (lastX, lastY) = (x, y);
        }
    }
    part.curves.Add(curve);
}

var phrases = Phrases();
var made = new List<object>();
var index = 0;
foreach (var phrase in phrases) {
    using var stop = new CancellationTokenSource();
    var result = renderer.Render(phrase, new Progress(phrase.phones.Length), 0, stop, false);
    var frameMs = singer.dsConfig.frameMs();
    var variance = singer.getVariancePredictor().Process(phrase);
    if (variance.breathiness == null || variance.tension == null || Math.Abs(variance.frameMs - frameMs) > 1e-3)
        throw new Exception("The comparison needs a variance model of breathiness and tension with the frames of the acoustic model.");
    var file = $"{output}.{index++}.f32";
    File.WriteAllBytes(file, result.samples.SelectMany(BitConverter.GetBytes).ToArray());
    made.Add(new {
        file, sampleRate = 44100, startMs = result.positionMs - result.leadingMs,
        phonemes = phrase.phones.Select(p => new { p.phoneme, startMs = p.positionMs, endMs = p.endMs, note = p.noteIndex }),
        // What the models get, every 5 ticks: with the "pitd" curve.
        pitchMs = phrase.pitches.Select((_, i) => project.timeAxis.TickPosToMsPos(phrase.position - phrase.leading + i * 5)),
        pitch = phrase.pitches.Select(p => p / 100),
        breathiness = variance.breathiness.Select(v => DiffSingerUtils.ApplyVarianceDelta(Ustx.BREC, v, score.Curves?.GetValueOrDefault("brec") ?? 0)),
        tension = variance.tension.Select(v => DiffSingerUtils.ApplyVarianceDelta(Ustx.TENC, v, score.Curves?.GetValueOrDefault("tenc") ?? 0)),
        varianceFrameMs = variance.frameMs,
    });
}
File.WriteAllText($"{output}.json", JsonSerializer.Serialize(new {
    openutau = typeof(DiffSingerRenderer).Assembly.GetName().Version!.ToString(), runner = Preferences.Default.OnnxRunner, pitches, phrases = made,
}));
Console.WriteLine($"{made.Count} phrases");
Environment.Exit(0);

record ScoreNote(int Position, int Duration, int Tone, string Lyric);
record Score(double Bpm, string Phonemizer, Dictionary<string, int>? Curves, ScoreNote[] Notes);
class ToConsole : Serilog.Core.ILogEventSink {
    public void Emit(Serilog.Events.LogEvent e) => Console.WriteLine($"[{e.Level}] {e.RenderMessage()} {e.Exception?.Message}");
}
