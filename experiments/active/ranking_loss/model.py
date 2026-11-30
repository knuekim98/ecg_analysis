"""Unchanged JS architecture; only the training objective differs."""
from ecg.beat.consistency import ConsistencyModel

RANK_WEIGHTS = {'beat-rank-control': 0., 'beat-rank-logistic': .1}
MODEL_NAMES = tuple(RANK_WEIGHTS)
WEIGHTS = dict.fromkeys(MODEL_NAMES, 1.)
PROTOCOLS = {8: 'ranking_internal8_v1', 9: 'ranking_confirmation9_v1'}


class RankingModel(ConsistencyModel):
    def __init__(self, name):
        if name not in MODEL_NAMES:
            raise ValueError(name)
        super().__init__('beat-two-view-js')
        self.name = name


def ranking_settings(name, fold):
    return dict(protocol=PROTOCOLS[fold], weight=RANK_WEIGHTS[name],
                surrogate='softplus_negative_logit_difference',
                pairs='all_positive_negative_record_pairs_within_batch',
                reduction='pair_mean_then_fixed_class_mean_missing_pairs_zero',
                views='mean_of_two_view_losses', validation_fold=fold,
                train_folds=list(range(1, fold)), selection='minimum_original_window_validation_BCE')
