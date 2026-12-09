using System.Collections.ObjectModel;
using System.Globalization;
using System.Text.Json.Nodes;
using CommunityToolkit.Mvvm.ComponentModel;
using SnesGym.Desktop.Engine;

namespace SnesGym.Desktop.ViewModels;

/// <summary>Itens do game.json na tela. Cada um guarda o objeto original e só troca os campos que a tela edita.</summary>
public abstract class JsonItem : ObservableObject
{
    protected JsonItem(JsonObject? source) => Source = source?.DeepClone() as JsonObject ?? [];

    protected JsonObject Source { get; }

    public abstract JsonObject ToJson();

    protected static decimal Dec(JsonNode? node, string key, double fallback) => (decimal)GameDocument.Number(node, key, fallback);
}

public sealed partial class ButtonToggle(string name, bool on) : ObservableObject
{
    public string Name { get; } = name;

    [ObservableProperty] private bool on = on;
}

public sealed partial class ActionItem : JsonItem
{
    public ActionItem(JsonObject? source = null) : base(source)
    {
        name = GameDocument.Text(Source, "name");
        var pressed = Source["buttons"] is JsonArray a ? a.Select(b => b?.GetValue<string>()).ToHashSet() : [];
        Buttons = new(GameDocument.SnesButtons.Select(b => new ButtonToggle(b, pressed.Contains(b))));
    }

    [ObservableProperty] private string name;

    public ObservableCollection<ButtonToggle> Buttons { get; }

    public override JsonObject ToJson()
    {
        var o = (JsonObject)Source.DeepClone();
        GameDocument.SetText(o, "name", Name);
        o["buttons"] = new JsonArray(Buttons.Where(b => b.On).Select(b => (JsonNode)b.Name).ToArray());
        return o;
    }
}

public sealed partial class SignalItem : JsonItem
{
    public SignalItem(JsonObject? source = null) : base(source)
    {
        name = GameDocument.Text(Source, "name");
        expr = GameDocument.Text(Source, "expr");
        kind = GameDocument.Text(Source, "kind", "u8");
        domain = GameDocument.Text(Source, "domain", "WRAM");
        address = Source["address"] switch
        {
            JsonValue v when v.TryGetValue<string>(out var s) => s,
            JsonValue v when v.TryGetValue<long>(out var n) => "0x" + n.ToString("X4", CultureInfo.InvariantCulture),
            _ => "",
        };
    }

    [ObservableProperty] private string name;
    [ObservableProperty] private string address;
    [ObservableProperty] private string kind;
    [ObservableProperty] private string domain;
    [ObservableProperty] [NotifyPropertyChangedFor(nameof(IsMemory))] private string expr;
    [ObservableProperty] private string liveValue = "–";

    public bool IsMemory => Expr.Trim().Length == 0;

    public override JsonObject ToJson()
    {
        var o = (JsonObject)Source.DeepClone();
        GameDocument.SetText(o, "name", Name);
        if (IsMemory)
        {
            o.Remove("expr");
            GameDocument.SetText(o, "address", Address);
            GameDocument.SetText(o, "kind", Kind);
            GameDocument.SetText(o, "domain", Domain);
        }
        else
        {
            foreach (var key in new[] { "address", "kind", "domain" })
            {
                o.Remove(key);
            }
            GameDocument.SetText(o, "expr", Expr);
        }
        return o;
    }
}

public sealed partial class RewardItem : JsonItem
{
    public RewardItem(JsonObject? source = null) : base(source)
    {
        id = GameDocument.Text(Source, "id");
        label = GameDocument.Text(Source, "label");
        kind = GameDocument.Text(Source, "kind", "step");
        weight = Dec(Source, "weight", 0);
        enabled = GameDocument.Flag(Source, "enabled", true);
        when = GameDocument.Text(Source, "when");
        value = GameDocument.Text(Source, "value");
        every = Dec(Source, "every", 1);
        clip = GameDocument.Text(Source, "clip", "both");
        steps = Dec(Source, "steps", 60);
        outcome = GameDocument.Text(Source, "outcome", "finished");
        ignoreHold = GameDocument.Flag(Source, "ignore_hold");
    }

    public static readonly string[] Clips = ["both", "gain", "loss"];

    [ObservableProperty] private string id;
    [ObservableProperty] private string label;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(UsesValue), nameof(UsesEvery), nameof(UsesSteps), nameof(UsesOutcome), nameof(UsesHold))]
    private string kind;

    [ObservableProperty] private decimal weight;
    [ObservableProperty] private bool enabled;
    [ObservableProperty] private string when;
    [ObservableProperty] private string value;
    [ObservableProperty] private decimal every;
    [ObservableProperty] private string clip;
    [ObservableProperty] private decimal steps;
    [ObservableProperty] private string outcome;
    [ObservableProperty] private bool ignoreHold;

    public bool UsesValue => Kind is "delta" or "record" or "chain";
    public bool UsesEvery => Kind == "milestone";
    public bool UsesSteps => Kind is "stall" or "miss" or "chain";
    public bool UsesOutcome => Kind == "end";
    public bool UsesHold => Kind is "progress" or "milestone";

    public string Title => Label.Length > 0 ? Label : Id;

    partial void OnLabelChanged(string value) => OnPropertyChanged(nameof(Title));

    partial void OnIdChanged(string value) => OnPropertyChanged(nameof(Title));

    public override JsonObject ToJson()
    {
        var o = (JsonObject)Source.DeepClone();
        GameDocument.SetText(o, "id", Id);
        GameDocument.SetText(o, "label", Label);
        GameDocument.SetText(o, "kind", Kind);
        GameDocument.SetNumber(o, "weight", (double)Weight);
        if (Enabled)
        {
            o.Remove("enabled");
        }
        else
        {
            o["enabled"] = false;
        }
        GameDocument.SetText(o, "when", When);
        GameDocument.SetText(o, "value", UsesValue ? Value : null);
        GameDocument.SetText(o, "clip", UsesValue && Clip != "both" ? Clip : null);
        GameDocument.SetNumber(o, "every", UsesEvery ? (double)Every : null);
        GameDocument.SetNumber(o, "steps", UsesSteps ? (double)Steps : null);
        GameDocument.SetText(o, "outcome", UsesOutcome ? Outcome : null);
        if (UsesHold && IgnoreHold)
        {
            o["ignore_hold"] = true;
        }
        else
        {
            o.Remove("ignore_hold");
        }
        return o;
    }

    /// <summary>Peso e liga/desliga sobre outro objeto de recompensa (ajuste ao vivo que não mexe no resto).</summary>
    public void ApplyTuning(JsonObject target)
    {
        GameDocument.SetNumber(target, "weight", (double)Weight);
        if (Enabled)
        {
            target.Remove("enabled");
        }
        else
        {
            target["enabled"] = false;
        }
    }
}

public sealed partial class EndRuleItem : JsonItem
{
    public EndRuleItem(JsonObject? source = null) : base(source)
    {
        when = GameDocument.Text(Source, "when");
        outcome = GameDocument.Text(Source, "outcome", "finished");
    }

    [ObservableProperty] private string when;
    [ObservableProperty] private string outcome;

    public override JsonObject ToJson()
    {
        var o = (JsonObject)Source.DeepClone();
        GameDocument.SetText(o, "when", When);
        GameDocument.SetText(o, "outcome", Outcome);
        return o;
    }
}

public sealed partial class StartStateItem(string name, bool used) : ObservableObject
{
    public string Name { get; } = name;

    [ObservableProperty] private bool used = used;
}
