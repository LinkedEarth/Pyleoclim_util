# Pyleoclim_util

## Downstream check: PyleoTutorials

Passing CI is not enough. The [PyleoTutorials](https://github.com/LinkedEarth/PyleoTutorials) repo
(local clone: `/Users/julieneg/Documents/GitHub/PyleoTutorials`) shows how to use Pyleoclim, and its
`environment.yml` installs Pyleoclim from `master`. A change merged here reaches the tutorials right away.

**Any change to the Pyleoclim codebase needs a check for downstream effects in PyleoTutorials:**

1. List what the change touches that users can see: public functions, methods and their arguments,
   defaults, return values, log contents, warnings, plot output and file formats.
2. Search the tutorial notebooks for each item, outside `.ipynb_checkpoints/`. For example:
   `grep -l "previous_trend" /Users/julieneg/Documents/GitHub/PyleoTutorials/notebooks/*.ipynb`.
   Read the matching cells to see whether they would break or give different results.
3. If a notebook is affected, open an issue in `LinkedEarth/PyleoTutorials` that names the notebook,
   the cells, the Pyleoclim change (with its PR or issue link) and a suggested fix. Link that issue
   from the Pyleoclim PR description.
4. Don't run the tutorial notebooks yourself; the user runs them locally (and CI runs them with nbmake).
5. Tell the user which notebooks are affected, or that none are.
