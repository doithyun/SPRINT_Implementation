"""Read-only artifact validation and bounded GPU smoke tests; no API calls."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output')
    parser.add_argument('--uncertainty')
    args = parser.parse_args()
    import pandas as pd
    import torch
    from utils import load_pickle, set_random_seed
    data = ROOT / 'dataset/beauty'
    frames = {s: load_pickle(data / f'df_{s}.pkl') for s in ['train', 'valid', 'test']}
    if args.uncertainty:
        df = pd.read_csv(args.uncertainty)
        columns = ['session_id', 'in_session_entropy', 'target_item_entropy', 'rrf_score', 'rank_rrf', 'rank_in', 'rank_target']
        assert all(c in df for c in columns)
        assert not df[columns].isna().any().any()
        assert df.session_id.is_unique
        assert set(df.session_id) == set(frames['train'].session_id)
        for col in ['rank_rrf', 'rank_in', 'rank_target']:
            assert sorted(df[col]) == list(range(1, len(df) + 1))
        expected = 1 / (60 + df.rank_in) + 1 / (60 + df.rank_target)
        assert (expected - df.rrf_score).abs().max() < 1e-12
        q = pd.qcut(df.rank_rrf, 10, labels=False) + 1
        sf = load_pickle(data / 'SF_map.pkl').coalesce().to_dense()
        selected = df.loc[q == 1, 'session_id'].astype(int).tolist()
        assert sf[selected].count_nonzero() > 0, 'Selected sessions have no supplied intent labels'
        print({'sessions': len(df), 'selected_sessions': len(selected),
               'selected_intent_nnz': sf[selected].count_nonzero().item()})
        return

    assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0)
    from torch.utils.data import DataLoader
    import main as training
    from load_method import load_method, load_embeddings
    counts = {}
    for split, df in frames.items():
        assert {'session_id', 'item_id'}.issubset(df.columns)
        assert not df[['session_id', 'item_id']].isna().any().any()
        assert df.groupby('session_id').size().min() >= 2
        counts[split] = {'sessions': int(df.session_id.nunique()), 'interactions': len(df)}
    ids = sorted(frames['train'].item_id.unique().tolist())
    assert ids == list(range(len(ids))), 'Item IDs must be contiguous and zero based'
    for df in frames.values():
        assert set(df.item_id).issubset(set(ids))
    session_ids = sorted(frames['train'].session_id.unique().tolist())
    assert session_ids == list(range(len(session_ids))), 'SF_map assumes contiguous session IDs'
    sf = load_pickle(data / 'SF_map.pkl').coalesce()
    id2intent = load_pickle(data / 'id2intent.pkl')
    assert sf.shape[0] <= len(session_ids) and sf.shape[1] == len(id2intent)
    semantic, intents = load_embeddings(str(data))
    assert semantic.shape[0] == len(ids) and intents.shape[0] == sf.shape[1]
    assert torch.isfinite(semantic).all() and torch.isfinite(intents).all()
    assert sf.values().numel() > 0 and torch.isfinite(sf.values()).all()
    report = {'splits': counts, 'items': len(ids), 'intent_map_shape': list(sf.shape),
              'intent_map_nnz': sf._nnz(), 'smoke_tests': {}}
    for method in ['backbone', 'SPRINT']:
        sys.argv = ['main.py', '--d', 'beauty', '--b', 'SASRec', '--m', method,
                    '--no-use_sem', '--use_fine', '--use_ni', '--use_pi']
        config = training.configure_args(training.parse_args())
        set_random_seed(config.random_seed)
        # Fresh copies: official SessionDataset increments item IDs in memory.
        train, valid, test, pop = training.load_data(config)
        metadata = training.load_session_metadata(config)
        assert metadata is not None and 'hard_samples' in metadata
        assert metadata.hard_samples.apply(len).max() <= 3, 'Official loader assumes at most 3 hard samples'
        train_loader, valid_loader, _ = training.create_dataloaders(train, valid, test, metadata, torch.device('cuda'), config)
        train_loader.dataset.neg_sampling()
        model, _, _ = load_method(len(ids), pop, train_loader, torch.device('cuda'), config)
        if method == 'SPRINT':
            assert model.semantic_embs is None
            assert model.use_fine and model.use_new and model.use_pseudo
            assert model.SF_map._nnz() > 0 and model.fine_intent_embs.weight.shape[0] == len(id2intent)
        batch = {k: v.cuda() for k, v in next(iter(train_loader)).items()}
        model.train()
        losses = model.loss(torch.nn.BCEWithLogitsLoss(), **batch)
        assert all(torch.isfinite(v).all() for v in losses.values())
        losses['total_loss'].backward()  # one batch, no optimizer update or checkpoint
        model.eval()
        with torch.no_grad():
            batch = {k: v.cuda() for k, v in next(iter(valid_loader)).items()}
            scores = model.predict(**batch)
            assert scores.shape == (len(batch['seq']), len(ids) + 1)
            assert torch.isfinite(scores).all()
        report['smoke_tests'][method] = {k: v.item() for k, v in losses.items()}
        del model, losses, batch, train_loader, valid_loader
        torch.cuda.empty_cache()
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
