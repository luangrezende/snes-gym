using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;

namespace SnesGym.Desktop.Engine;

/// <summary>
/// O game.json como árvore: o app troca só os campos que edita e mantém o resto (notas, rom_sha1, versus...).
/// A validação é do motor (`snes-gym game check`), não duplicada aqui.
/// </summary>
public sealed class GameDocument
{
    public static readonly string[] SnesButtons = ["Up", "Down", "Left", "Right", "B", "A", "Y", "X", "L", "R", "Select", "Start"];
    public static readonly string[] MemoryKinds = ["u8", "s8", "u16le", "s16le", "u32le", "u16", "s16", "u32", "s32"];
    public static readonly string[] TermKinds = ["progress", "milestone", "regress", "stall", "step", "delta", "record", "visit", "miss", "chain", "end"];
    public static readonly string[] Outcomes = ["finished", "failed"];

    private static readonly JsonSerializerOptions WriteOptions = new()
    {
        WriteIndented = true,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    private GameDocument(string path, JsonObject root)
    {
        FilePath = path;
        Root = root;
    }

    public string FilePath { get; }
    public JsonObject Root { get; }

    public string Id => Text(Root, "id");
    public string StatesDir => Path.Combine(Path.GetDirectoryName(FilePath)!, "states");

    public static GameDocument Load(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        var node = JsonNode.Parse(fs) as JsonObject ?? throw new FormatException($"{path} não é um objeto JSON");
        return new GameDocument(path, node);
    }

    /// <summary>Troca atômica: o treino relê o arquivo pela data e nunca vê metade dele.</summary>
    public void Save()
    {
        var tmp = FilePath + ".tmp";
        File.WriteAllText(tmp, Root.ToJsonString(WriteOptions) + "\n", new UTF8Encoding(false));
        for (var attempt = 0; ; attempt++)
        {
            try
            {
                File.Move(tmp, FilePath, overwrite: true);
                return;
            }
            catch (IOException) when (attempt < 20)
            {
                Thread.Sleep(25);
            }
            catch (UnauthorizedAccessException) when (attempt < 20)
            {
                Thread.Sleep(25);
            }
        }
    }

    public IEnumerable<string> StateFiles() =>
        Directory.Exists(StatesDir)
            ? Directory.GetFiles(StatesDir, "*.State").Select(Path.GetFileName).OfType<string>().Order(StringComparer.OrdinalIgnoreCase)
            : [];

    public static IReadOnlyList<GameEntry> List(string dataHome)
    {
        var dir = Path.Combine(dataHome, "games");
        if (!Directory.Exists(dir))
        {
            return [];
        }
        var games = new List<GameEntry>();
        foreach (var file in Directory.GetDirectories(dir).Select(d => Path.Combine(d, "game.json")).Where(File.Exists))
        {
            try
            {
                var doc = Load(file);
                games.Add(new GameEntry(doc.Id, Text(doc.Root, "name", doc.Id), file));
            }
            catch (Exception ex) when (ex is IOException or JsonException or FormatException)
            {
                var id = Path.GetFileName(Path.GetDirectoryName(file))!;
                games.Add(new GameEntry(id, id, file));
            }
        }
        return games.OrderBy(g => g.Name, StringComparer.CurrentCultureIgnoreCase).ToList();
    }

    public static string Text(JsonNode? node, string key, string fallback = "") =>
        node is JsonObject o && o[key] is JsonValue v && v.TryGetValue<string>(out var s) ? s : fallback;

    public static double Number(JsonNode? node, string key, double fallback = 0) =>
        node is JsonObject o ? AsNumber(o[key], fallback) : fallback;

    public static double AsNumber(JsonNode? node, double fallback = 0) =>
        node is JsonValue v
            ? v.TryGetValue<double>(out var d) ? d : v.TryGetValue<long>(out var l) ? l : v.TryGetValue<int>(out var i) ? i : fallback
            : fallback;

    public static bool Flag(JsonNode? node, string key, bool fallback = false) =>
        node is JsonObject o && o[key] is JsonValue v && v.TryGetValue<bool>(out var b) ? b : fallback;

    /// <summary>Grava o texto, ou tira a chave quando vazio (o motor usa o padrão dele).</summary>
    public static void SetText(JsonObject o, string key, string? value)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            o.Remove(key);
        }
        else
        {
            o[key] = value.Trim();
        }
    }

    public static void SetNumber(JsonObject o, string key, double? value)
    {
        if (value is null)
        {
            o.Remove(key);
        }
        else if (Math.Abs(value.Value % 1) < 1e-12 && Math.Abs(value.Value) < 1e15)
        {
            o[key] = (long)value.Value;
        }
        else
        {
            o[key] = value.Value;
        }
    }
}

public sealed record GameEntry(string Id, string Name, string Path)
{
    public override string ToString() => Name;
}

public sealed record GameSummary
{
    [JsonPropertyName("id")] public string Id { get; init; } = "";
    [JsonPropertyName("name")] public string Name { get; init; } = "";
    [JsonPropertyName("rom")] public string Rom { get; init; } = "";
    [JsonPropertyName("actions")] public int Actions { get; init; }
    [JsonPropertyName("rewards")] public int Rewards { get; init; }
    [JsonPropertyName("start_states")] public int StartStates { get; init; }
    [JsonPropertyName("problems")] public string[] Problems { get; init; } = [];
    [JsonPropertyName("ready")] public bool Ready { get; init; }
    [JsonPropertyName("champion")] public ChampionSummary? Champion { get; init; }
}

public sealed record ChampionSummary
{
    [JsonPropertyName("finished")] public bool Finished { get; init; }
    [JsonPropertyName("progress")] public double Progress { get; init; }
    [JsonPropertyName("seconds")] public double Seconds { get; init; }
    [JsonPropertyName("penalty_percent")] public double PenaltyPercent { get; init; }
    [JsonPropertyName("version")] public int Version { get; init; }
}
