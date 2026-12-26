# Implementation Plan: Auditor Model Role for Deep Review Cross-Verification

## Overview
Add an optional `AUDITOR` model role to enable cross-model verification of claim verification results in deep review mode, increasing reliability by verifying findings against an independent model.

## Detailed Tasks

### 1. Update `config/__init__.py`
- Add `AUDITOR = "auditor"` to the `ModelRole` enum (after `DECISION`)
- Add optional `auditor` provider configuration in `LLMConfig` (similar to other roles)
- Add `auditor` to the roles coerce validator if needed

### 2. Update `orchestrator.py` - `RolePool.build()`
- Modify the `build` class method to optionally include the auditor role
- When `ModelRole.AUDITOR` is in the roles set, build an auditor provider and spec
- Store auditor provider in `pool.providers[ModelRole.AUDITOR]`
- Store auditor spec in `pool.specs[ModelRole.AUDITOR]`
- Ensure the auditor is included when roles are auto-detected from config (in `_ensure_pool`)

### 3. Update `claims.py` - `_aggregate_passes()`
- Import `ModelRole.AUDITOR` at the top of the file
- Modify `_aggregate_passes()` to check if auditor is available in the pool
- When auditor is available and `passes >= 2`, use the auditor model for k-of-n verification
- The auditor should re-evaluate findings that have exactly 1 pass (going to arbitration)
- When auditor is not available, maintain current behavior (single-pass findings go to strong-model arbitration)

### 4. Update `budget.py` - `require_pricing()`
- Add `ModelRole.AUDITOR` to the pricing check loop (alongside STRONG, SMALL, VISION, DECISION)
- The pricing key format will be `{provider_name}/{model}` following existing convention
- An explicit `0.0` entry counts as priced (local models are free)

### 5. Update `orchestrator.py` - Pipeline integration
- In the `_stage_or_resume` or verify stage, check if auditor is available
- Pass auditor availability information to the claim verification logic
- Ensure SSE events reflect when auditor-assisted verification is happening

### 6. Update `claims.py` - `_arbitrate()` (optional enhancement)
- Consider adding auditor involvement in the arbitration gate
- When auditor is available, use it as an additional gate before strong-model arbitration

## Implementation Notes

### Pricing Format
The auditor model key should follow the existing pattern:
```
auditor/{provider_name}/{model}: {input_per_mtok: float, output_per_mtok: float}
```
Example in config:
```yaml
auditor:
  type: openai_compatible
  base_url: https://openrouter.ai/api/v1
  api_key_env: AUDITOR_API_KEY
pricing:
  auditor/openai/gpt-3.5-turbo: {input_per_mtok: 0.5, output_per_mtok: 1.5}
  auditor/openai/gpt-4o: {input_per_mtok: 10.0, output_per_mtok: 30.0}
```

### Code Changes Required

**config/__init__.py** - Add enum value and config support:
```python
AUDITOR = "auditor"  # added to ModelRole enum
```

**orchestrator.py** - RolePool.build() modifications:
```python
# After the existing role loop, add:
if ModelRole.AUDITOR in roles:
    role_cfg = cfg.llm.role(ModelRole.AUDITOR)
    pool.providers[ModelRole.AUDITOR] = build_provider(cfg.llm, role_cfg)
    pcfg = cfg.llm.providers[role_cfg.provider]
    pool.specs[ModelRole.AUDITOR] = ModelSpec(...)
```

**claims.py** - _aggregate_passes() modifications:
```python
# Check auditor availability
auditor_available = ModelRole.AUDITOR in getattr(pool, "providers", {})

# In the clustering logic, when auditor is available:
if auditor_available and len(cl["passes"]) >= 2:
    # Use auditor to re-verify
    ...
```

## Testing
- Add unit tests for the auditor role integration
- Test with auditor configured vs not configured
- Verify pricing validation works for auditor role
- Test the _aggregate_passes() logic with and without auditor

## Dependencies
- No new external dependencies
- Uses existing provider infrastructure
- Leverages existing budget tracking

## Acceptance Criteria
1. When auditor model is configured, it appears in the role pool
2. When auditor is available, _aggregate_passes() uses it for 2+ pass verification
3. When auditor is not configured, behavior is identical to current implementation
4. Pricing validation includes auditor role in auto/budget-driven mode
5. SSE events reflect auditor-assisted verification when applicable