from typing import Any, Dict, Optional

from ...shared.schema import DenoiseSpec
from ..report.utils import report_section_enabled, report_volatility_value
from .basic import (
    _get_raw_result,
    template_basic,
)


def _present_regime(answer: Dict[str, Any]) -> Dict[str, Any]:
    return {key: answer[key] for key in ('error', 'current_regime', 'states_last', 'warnings') if key in answer}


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
        from ..regime import regime_detect

        # Without the filter of the report, because smoothed prices do not have the real volatility.
        settings = {'hmm': {'n_states': p.get('hmm_states')}, 'bocpd': None}
        base.setdefault('sections', {})['regime'] = {
            method: _present_regime(_get_raw_result(
                regime_detect, symbol=symbol, timeframe=tf, method=method, params=own, start=start, end=end,
                lookback=p.get('regime_lookback'), detail='summary',
            )) for method, own in settings.items()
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
