from typing import Any, Dict, Optional

from ...shared.schema import DenoiseSpec
from ..report.utils import report_section_enabled, report_volatility_value
from .basic import (
    _get_raw_result,
    template_basic,
)


def template_advanced(
    symbol: str,
    horizon: int,
    denoise: Optional[DenoiseSpec],
    params: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    # Ensure a timeframe for subcalls
    p = dict(params or {})
    tf = str(p.get('timeframe', 'H1'))
    start = p.get('start')
    end = p.get('end')
    p['timeframe'] = tf
    p.setdefault('search_profile', 'medium')
    p.setdefault('forecast_ci_alpha', 0.1)
    p.setdefault('patterns_mode', 'classic')
    p.setdefault('patterns_extra_modes', ['elliott'])
    
    base = template_basic(symbol, horizon, denoise, p)
    
    if isinstance(base, str):
        # If base is a string (error), return it
        return {'error': f'template_basic returned string: {base}'}
    elif not isinstance(base, dict):
        return {'error': f'template_basic returned unexpected type: {type(base)}'}

    # Rest of the function continues as before...

    p = dict(params or {})
    if report_section_enabled(p, 'regime'):
        # Regime summaries
        from ..regime import regime_detect
        bocpd = _get_raw_result(regime_detect,
            symbol=symbol,
            timeframe=tf,
            fetch_limit=int(p.get('regime_limit', 1500)),
            start=start,
            end=end,
            method='bocpd', threshold=float(p.get('cp_threshold', 0.6)), detail='summary', lookback=int(p.get('regime_lookback', 300)),
            denoise=denoise,
        )
        hmm = _get_raw_result(regime_detect,
            symbol=symbol,
            timeframe=tf,
            fetch_limit=int(p.get('regime_limit', 1500)),
            start=start,
            end=end,
            method='hmm', params={'n_states': int(p.get('hmm_states', 3))}, detail='compact', lookback=int(p.get('regime_lookback', 300)),
            denoise=denoise,
        )
        base.setdefault('sections', {})['regime'] = {
            'bocpd': bocpd if 'error' in bocpd else {'summary': bocpd.get('summary')},
            'hmm': hmm if 'error' in hmm else {'summary': hmm.get('summary')},
        }

    # HAR-RV volatility summary
    if report_section_enabled(p, 'volatility_har_rv'):
        from ..forecast import forecast_volatility_estimate
        har = _get_raw_result(
            forecast_volatility_estimate,
            symbol=symbol,
            timeframe=tf,
            horizon=int(horizon),
            method='har_rv',
            start=start,
            end=end,
            denoise=denoise,
        )
        sigma = report_volatility_value(har, ('volatility_horizon', 'horizon_sigma_price'), horizon=horizon)
        if sigma is None:
            base['sections']['volatility_har_rv'] = {
                'error': har.get('error') or 'HAR-RV returned no usable horizon value.',
            }
        else:
            base['sections']['volatility_har_rv'] = {
                'volatility_per_bar': report_volatility_value(
                    har, ('volatility_per_bar', 'sigma_bar_price'), horizon=horizon,
                ),
                'volatility_horizon': sigma,
            }

    return base
