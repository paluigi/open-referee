# Implementation Plan: Per-Section Budget Tracking and Preview

## Overview
Add per-stage accumulated cost tracking and per-section budget breakdown so users can see which sections consume the most budget during a review run.

## Tasks (Priority Order)

### 1. Orchestrator State Tracking
- Add `accumulated_cost: float = 0.0` and `section_costs: dict[str, float] = {}` to `ReviewPipeline.__init__()`
- Add `stage_costs: dict[str, float] = {}`
- Create `_track_cost(cost: float, stage: Stage | None = None)` method
- Call `_track_cost()` after each stage in `run()` method

### 2. BudgetHarness.status() Enhancement
- Add `section_breakdown: dict[str, float]` to returned status dict
- Add `stage_breakdown: dict[str, str]` for stage-wise cost info
- Compute based on ledger calls mapped to sections

### 3. New API Endpoint
- Add `GET /api/preview-budget` in `server/app.py`
- Accepts optional `run_id` parameter
- Returns `{section_path: estimated_cost, total_estimate: float}`
- Uses DocumentStats and PlanKnobs for estimation

### 4. SSE Events Enhancement
- Modify `_emit()` payload to include `cost_usd` and optional `section`
- Front-end accumulates costs per section from events
- Add cost data to stage events

### 5. Report Integration
- Include per-section cost breakdown in report metadata
- Add "Budget by Section" section to report JSON/PDF

## Key Code Changes

### orchestrator.py - ReviewPipeline:
```python
self.accumulated_cost = 0.0
self.section_costs: dict[str, float] = {}
self.stage_costs: dict[str, float] = {}

def _track_cost(self, cost: float, stage: Stage | None = None):
    self.accumulated_cost += cost
    if stage:
        self.stage_costs[stage] = self.stage_costs.get(stage, 0.0) + cost
    # Distribute approximately across sections
    if self._ingested_doc and stage:
        chars_per_section = max(1, len(self._ingested_doc.full_text()) / max(1, len(self._ingested_doc.sections)))
        for s in self._ingested_doc.sections:
            s_key = ".".join(s.path) if s.path else "root"
            self.section_costs[s_key] = self.section_costs.get(s_key, 0.0) + cost / len(self._ingested_doc.sections)
```

### app.py - New Endpoint:
```python
@app.get("/api/preview-budget")
async def budget_preview(run_id: str = None, cfg: Config = Depends(get_cfg)):
    # If run_id: load saved preview from state
    # If paper: ingest and compute preview
    # Return per-section estimates
```

## Acceptance Criteria
1. accumulated_cost tracked through pipeline stages
2. section_costs provides per-section breakdown (approximate)
3. /api/preview-budget returns meaningful estimates
4. SSE events include cost data
5. Report includes section budget metadata
6. No performance degradation
7. Backward compatible