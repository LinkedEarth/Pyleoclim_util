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

## Docstrings must match the code

**Whenever you change a function's or method's behavior, update its docstring in the same change.**
The docstrings are the API reference on Read the Docs, and their `.. jupyter-execute::` examples run
when the docs are built.

1. Check every section against the code: Parameters (names, types, defaults, options), Returns (what
   is actually returned, including log entries), Raises and warnings, See also, and Notes.
2. Keep the examples runnable and self-contained, with their imports, and make sure they still show
   what the text says they show.
3. When you edit a function, read its whole docstring. Fix mismatches you find even if your change didn't
   cause them, such as parameters that no longer exist, `DESCRIPTION` placeholders or wrong defaults,
   and mention them in the commit or PR.
4. A function that you add needs a full numpydoc docstring with an example.
