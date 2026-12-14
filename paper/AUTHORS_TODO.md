# Author byline TODO (fill in before submission)

> **Current state:** the manuscript byline is **"Anonymous for peer review"**.
> Replace the placeholders below, then update the files listed in "Files to update" and rebuild.

## Author list (order = contribution order)

| # | Full name | Affiliation (department, institution, city, country) | ORCID | Corresponding? | Contribution (CRediT) |
|---|-----------|-------------------------------------------------------|-------|----------------|------------------------|
| 1 | <First M. Last> | <Dept., Univ., City, Country> | 0000-0000-0000-0000 | **yes** | Conceptualization, Methodology, Software, Writing — original draft |
| 2 | <First M. Last> | <Dept., Univ., City, Country> | 0000-0000-0000-0000 | no | Data curation, Investigation, Writing — review & editing |
| 3 | <First M. Last> | <Dept., Univ., City, Country> | 0000-0000-0000-0000 | no | Supervision, Funding acquisition, Writing — review & editing |

## Corresponding author

- **Name:** <First M. Last>
- **Email:** <name@institution.edu>
- **Postal address (if required by venue):** <street, city, postcode, country>

## Acknowledgements / funding (fill in as applicable)

- Funding: <grant agency, grant number>
- Data acknowledgements: VWBT authors (Yin et al. 2025), NOAA CO-OPS, NDBC, ECMWF ERA5, WebCOOS, RipVIS, RipAID.

## Files to update when the real byline is supplied

1. `paper/manuscript_draft.md` — title-page byline block + affiliations + corresponding-author footnote + (if present) acknowledgements section.
2. `paper/paper.md` — same fields (this is the build source for the HTML/DOCX).
3. **Rebuild outputs** after editing:
   - `python paper/build_paper_docx.py` → regenerates `paper/SurfHazard_VWBT_manuscript.docx`
   - `python paper/build_paper_html.py` → regenerates `paper/paper.html`

## Do NOT touch

- Any numeric result, table, or figure in `outputs/locked_results_v1/` or `outputs/innovation/physics_loco_compare_metrics.json`.
- The reference list — only `VERIFIED` entries from `outputs/innovation/literature_review.md` may be cited.
