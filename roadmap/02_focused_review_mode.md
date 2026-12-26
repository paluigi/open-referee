# Implementation Plan: Focused Review Mode for Specific Paper Sections

## Overview
Allow users to review specific sections of a paper rather than the entire document, enabling targeted reviewing of methods, results, or other critical sections.

## Detailed Tasks

### 1. Update `server/app.py` - API Endpoint
- Add a new POST endpoint `/api/reviews/focused` that accepts:
  - `paper: UploadFile = File(...)`
  - `sections: list[str] = Form(...)` - list of section paths/titles to focus on
  - `depth: str = Form(default="standard")`
  - `budget: float = Form(default=None)`
  - Other existing form parameters
- The endpoint should create a ReviewPipeline with a section filter

### 2. Update `orchestrator.py` - ReviewPipeline.__init__()
- Add `focused_sections: list[str] = None` parameter to `__init__`
- Store the focused sections list
- Modify the `run()` method to respect the section filter:
  - After triage, identify which sections match the filter
  - Skip section-specific lens verification for non-selected sections
  - Skip whole-paper verify/challenge for non-selected sections (but still run triage/claims)
  - Still run claim inventory on the full document (claims don't respect section filters easily)
  - Adjust the venue block to only include selected sections

### 3. Update `orchestrator.py` - Section Filtering Logic
- Add helper method `_is_selected_section(section_path: list[str]) -> bool`
  - Compare section path against the focused_sections list
  - Handle partial matches (e.g., "3" matches "3.Methods")
- Modify `_lenses_for()` to skip lenses for non-selected sections
- Modify `_challenge()` to skip section challengers for non-selected sections
- Modify `_verify()` to skip section lenses for non-selected sections

### 4. Update `orchestrator.py` - Budget Estimation
- Add section-specific budget estimation in `_init_budget()`
- When sections are filtered, reduce the expected claim count and lens count proportionally
- Expose the filtered budget estimate in the API response

### 5. Update `server/app.py` - Section Filter Form
- Update the settings/review form to accept section selection
- Could be a multi-select dropdown of section titles
- Or allow free-form section path entry
- Pass selected sections to the `/api/reviews` endpoint

### 6. Update Templates - `review.html`
- Add section selection UI when focused review mode is active
- Show which sections will be included/excluded
- Display progress per selected section

### 7. Update Run History and Reporting
- Persist which sections were focused in the run state
- Include section filter info in the run report metadata
- Add API endpoint `/api/reviews/{run_id}/focused-sections`

### 8. Backward Compatibility
- When `focused_sections` is None or empty, behave exactly as current review mode
- No breaking changes to existing endpoints
- Existing reviews without section filter work unchanged

## Implementation Details

### Section Matching Logic
```python
def _is_selected_section(self, section_path: list[str], focused: list[str]) -> bool:
    """Check if a section path matches the user's focus selection."""
    section_str = ".".join(section_path) if section_path else "root"
    for f in focused:
        if section_str.startswith(f) or f.startswith(section_str):
            return True
    return False
```

### Pipeline Modifications Summary
- **Triage**: Always runs (needed for claim inventory and search queries)
- **Claim Inventory**: Runs on full document (claims are global)
- **Survey/Scout**: Runs on full document (literature context is global)
- **Verify**: Section lenses only for selected sections
- **Challenge**: Section challengers only for selected sections
- **Whole-paper verify/challenge**: Only if entire paper is selected or no filter
- **Bibliography/Meta/Validate**: Always run (global operations)
- **Assemble**: Include only comments from selected sections

### API Changes

**New Endpoint:**
```python
@app.post("/api/reviews/focused")
async def start_focused_review(
    paper: UploadFile = File(...),
    sections: list[str] = Form(...),
    depth: str = Form(default="standard"),
    budget: float = Form(default=None),
    cfg: Config = Depends(get_cfg),
):
    # Create pipeline with focused_sections
    pipeline = ReviewPipeline(
        cfg,
        run_id=run_id,
        budget_usd=budget,
        depth=depth,
        focused_sections=sections,
    )
    ...
```

### Testing Considerations
- Test with no sections selected (backward compatibility)
- Test with single section selected
- Test with multiple sections selected
- Test that non-selected sections produce no comments
- Verify budget estimates are reduced proportionally
- SSE events show correct stage progression

## Acceptance Criteria
1. New `/api/reviews/focused` endpoint works correctly
2. When sections are selected, only those sections produce comments in the report
3. When no sections are selected (empty list), behavior matches standard review mode
4. Budget estimates reflect the reduced scope
5. SSE events progress correctly through applicable stages
6. Report includes metadata about which sections were focused
7. No breaking changes to existing review endpoints