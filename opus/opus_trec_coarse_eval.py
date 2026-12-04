"""Opus 5.5 (Claude Code) zero-shot coarse labels for TREC test (500), labeled without seeing gold."""
import json, collections
from sklearn.metrics import classification_report, confusion_matrix

CODES = {'A':'ABBR','E':'ENTY','D':'DESC','H':'HUM','L':'LOC','N':'NUM'}
RAW = """
NLHDNNHEDD LHNHNNEHDN HDLDDHDLLL NLDNNNLNNN EDDDEENDNH DHHDDANLLN LHLELHEDNL NNLHLDENNH DNHNNDDHDL EDNNHLNDDN
DHDHLDNELN EDNHEHNENL NNDHNHNNDN NHDEDLLHED DELEDEHEDD EHDNHLLDLL DDNLELNDLH NNNDLLLNEN LDLDEHHDLE NNNNDLEHEE
ELHENLHNDD NNLLDEDEND DNDNLENDLH NHDNHDLDLN LDDDDLDDDD HLEEDLNEDN HHNENDDLND EDDHDDDNAE EHADLDDDDD LDNEDDENEE
ANDNNLHLHN LLNDLDHLEL DNAENADNND DNEENLDEDN NENHNHEDND NLEEDHNNDE DDENDNEEDL NEDDENLDAD HHEHNNDHDD HDENDDDNNL
HENANLDLND HELAEDDDHH NLEDLLDLDH DELHDDDNAE HELEHELHNE EEENNNELDD HELNLEDHDD DDENEEDLEL EEEDLDLNEE DDDNNHENED
"""
groups = RAW.split()
assert len(groups) == 50 and all(len(g) == 10 for g in groups), [len(g) for g in groups]
preds = [CODES[c] for c in ''.join(groups)]

data = json.load(open('data/trec/trec_test.json'))
out = [{'id': x['id'], 'text': x['text'], 'pred_coarse': p, 'gold_coarse': x['label-coarse'],
        'correct': p == x['label-coarse']} for x, p in zip(data, preds)]
json.dump(out, open('opus/opus_trec_test_coarse_predictions.json', 'w'), ensure_ascii=False, indent=2)

y = [o['gold_coarse'] for o in out]
acc = sum(o['correct'] for o in out) / len(out)
labels = sorted(set(y))
print(f"Accuracy: {acc:.4f} ({sum(o['correct'] for o in out)}/{len(out)})\n")
print(classification_report(y, preds, labels=labels, digits=4))
print('Confusion (rows=gold, cols=pred):', labels)
for l, r in zip(labels, confusion_matrix(y, preds, labels=labels)): print(f'{l:5}', r)
print('\nErrors:')
for o in out:
    if not o['correct']: print(f"{o['id']:3} gold={o['gold_coarse']:4} pred={o['pred_coarse']:4} {o['text']}")
