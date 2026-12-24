"""Repair frozen v6.2 card text without training a new BPE vocabulary."""

import json
import os
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp.v62.audit_decks_pipeline import garbled_prompt
from exp.v62.tokenizer import V62Tokenizer

ASSETS = Path(os.getenv("HEARTHPILOT_WORK_ROOT", "runs")).resolve()
SOURCE = ASSETS / "v6.2/v6.2.0/tokenizer.json"
OUTPUT = ASSETS / "v6.2/v6.2.3/tokenizer_statefix_1218.json"
EXPORT = ASSETS / "data/cards-export.json"

# In the old prompts, a dynamic @ became a literal upgrade separator.
# Leave genuinely state-dependent quantities symbolic outside the audited decks.
S1 = {
    "JAIL_EVENT_101hp": 2, "CATA_585": 8, "CATA_581": 1, "TLC_517": 1,
    "BE_005": 2, "BE_726": 2, "BE_090t1": 2, "BE_090t2": 2, "BE_090t3": 2,
    "BE_287": 1, "BE_287e": 1, "BE_287e2": 1, "END_011": 3,
    "JAIL_801": 3, "JAIL_803": 3, "JAIL_805": 3,
    "BE_085": 2, "BE_327": 2, "EDR_895t": 3, "DAL_009": 1,
    "CATA_480": 3, "JAIL_327": 3, "TIME_700": 3,
    "TIME_009t1": 3, "TIME_009t2": 3, "TIME_009t2e": 3,
}


def clean(cid, prompt, export):
    if cid == "FIR_907":
        return prompt.split(" | Summon a ")[0] + (
            " | Summon a 1-Cost minion. Gain 1 Armor. Draw 1 card. "
            "Refresh 1 Mana Crystal. (Improves each use!)")
    if "~GAMEPLAY" in prompt:
        return prompt.split("~GAMEPLAY")[0].rstrip().replace("& ", " ")
    if cid in {"LOOT_526d", "TOT_109t"}:
        return prompt.rsplit(" | ", 1)[0] + " | Dormant."
    if cid == "CATA_464t":
        return prompt.replace("Deal / Upgraded: damage.", "Deal damage equal to Blackwing Experiment's Attack at death.")
    if cid == "CAP_405tb3":
        return prompt.split(" | In /")[0] + " | In N turns, trigger both chosen effects."
    if cid == "EDR_851p":
        return prompt.split(" | Summon ")[0] + " | Summon N Wisps. Deal N damage randomly split among all enemies."
    if cid == "EDR_840t1e":
        source = export["EDR_840t"]
        text = " ".join(re.sub(r"<[^>]+>|\[x\]", "", source["Text"]).split())
        return (prompt.split(" | Effect:")[0] + " | Effect: Dormant. Awaken in 2 turns."
                + f" | Source ({source['Name']}): {text}")
    if "Dormant. Awaken in" in prompt:
        duration = re.search(r"Dormant for ([\d,]+ turns?)", prompt)
        return prompt.replace("/ Upgraded: |4(turn, turns)", duration[1] if duration else "N turns")
    # Remove empty upgrade suffixes, client spell-damage markers and live progress annotations.
    prompt = re.sub(r"(?: / Upgraded:)+(?: spelldmg| \( / Upgraded:.*\))?$", "", prompt)
    value = str(S1.get(cid, "N"))
    prompt = prompt.replace("/ Upgraded:", value).replace("N / N", "N/N").replace("+ N /+ N", "+N/+N")
    prompt = re.sub(r"\|4\([^,]+,\s*([^)]+)\)", r"\1", prompt)
    if cid in export and "remaining Mana" in export[cid]["Text"]:
        prompt = prompt.replace("N/N", "X/X").replace("N damage", "X damage").replace(
            "All numbers on this card equal", "X equals")
    return prompt.replace("a X/X", "an X/X").replace("a N/N", "an N/N").replace("{0}", "the stored spell")


def main():
    tok = V62Tokenizer.load(SOURCE)
    export = {c["Id"]: c for c in json.loads(EXPORT.read_text(encoding="utf-8-sig"))}
    if len(tok.vocab) != 4096 or (OUTPUT.exists() and OUTPUT.samefile(SOURCE)):
        raise ValueError("Unexpected vocabulary or unsafe output path")
    patches = {}
    for cid, ids in tok.card_tokens.items():
        prompt = tok.decode_text(ids)
        if garbled_prompt(prompt):
            patches[cid] = clean(cid, prompt, export)
    patches["GLOBAL_COMPLETED_RITUALS"] = (
        "Global progress counter | Number of Rituals completed by this player this game (unlocks Kith'ix).")
    for cid, prompt in patches.items():
        encoded = tok.encode_text(prompt)
        if garbled_prompt(prompt) or tok.decode_text(encoded) != prompt:
            raise ValueError(f"Invalid patched prompt for {cid}: {prompt}")
        tok.card_tokens[cid] = tuple(encoded)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tok.save(OUTPUT)
    print(f"Patched {len(patches) - 1} prompts and added the Ritual counter: {OUTPUT}")


if __name__ == "__main__":
    main()
