"""Transport-independent classification and warning for live trade mutations."""

LIVE_TRADE_MUTATION_TOOLS = frozenset({"trade_place", "trade_modify", "trade_close"})
# All other tools only read, apart from caches.
MUTATING_TOOLS = LIVE_TRADE_MUTATION_TOOLS | {
    "forecast_train",
    "forecast_models_delete",
    "forecast_models_cleanup",
    "forecast_task_cancel",
    "forecast_task_cancel_all",
}
# These tools sleep until something happens.
WAITING_TOOLS = frozenset({"wait_event", "forecast_task_wait"})
LIVE_TRADE_MUTATION_WARNING = (
    "LIVE ORDER WARNING: this command can send real MT5 trade requests when "
    "--dry-run false. Preview mode is the default."
)
