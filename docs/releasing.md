# Publishing a version

Nothing is published by itself. Every step below is started by a person, and only the first is needed
once.

## Once, before the first release

| Where | What | Why |
|---|---|---|
| [Zenodo](https://zenodo.org) | Sign in with GitHub and switch this repository on | Gives every GitHub release a DOI. It has to be on **before** the release |
| [PyPI](https://pypi.org/manage/account/publishing/) | Add a pending publisher: project `xai-ed`, this repository, workflow `release.yml`, environment `pypi` | Lets the workflow publish without a password |
| GitHub, Settings → Environments | Create `pypi`, with yourself as required reviewer | A second look before anything goes out: a version on PyPI can never be replaced |
| GitHub, Settings → Pages | Source: GitHub Actions | For the documentation site. Done on 27 Dec 2026 |

## Each time

1. **Choose the number.** Versions follow [semantic versioning](https://semver.org): the last number for
   fixes, the middle one for additions, the first when something people rely on breaks.
2. **Prepare it.** This writes the number into every file that names it and dates the changes:

    ```bash
    python scripts/release.py prepare 1.0.0
    ```

3. **Read the result** with `git diff`. Is the list of changes true and complete?
4. **Test it all**, then commit and push:

    ```bash
    make check && make web-check && make package
    ```

5. **Publish.** On GitHub: Actions → Release → Run workflow. It checks the numbers again, tries the package
   in an empty environment, and then publishes the GitHub release, and the package if you ticked PyPI.
6. **Afterwards**, add the DOI from Zenodo to `CITATION.cff` (`doi:`) and to the README.

The [documentation site](https://space-paragon1.github.io/Explainable-AI-XAI-for-education-decisions/) is
separate and does not follow the repository by itself: Actions → Publish documentation → Run workflow.

## The public demonstration

`demo/` holds everything a [Docker Space](https://huggingface.co/docs/hub/spaces-sdks-docker) on Hugging Face needs. The
class is small and simulated. Visitors may look at everything and try a plan. Everything else is refused, in the
browser and by the server, so nothing that a visitor types is sent, saved or shown to others. The server also
refuses to start as a demonstration with students who are not simulated.

**See it on your computer first:**

```bash
make demo
```

Then open <http://localhost:7860>. The first start takes five to ten minutes; later ones reuse the class in
`outputs/demo`. If another program has the port, choose one: `make demo DEMO_PORT=7861`.

To publish it:

1. On Hugging Face, create a Space: SDK *Docker*, template *Blank*. This
   [needs a paid plan](https://huggingface.co/docs/hub/spaces-overview) (seen on 27 Dec 2026), though the basic
   computer it runs on costs nothing more.
2. Upload `demo/Dockerfile` and `demo/README.md` to it. Nothing else: the Space fetches the code from GitHub.
3. Wait for the build, which trains the models.

It shows the code of the `master` branch as it was when the Space was built. After a release, set `REF` in the
Space's `Dockerfile` to its tag, so that the demonstration changes only when you say so.

The [nightly workflow](https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions/blob/master/.github/workflows/nightly.yml)
builds the same image and checks that it answers and keeps nothing.

## What 1.0.0 should mean

The roadmap ties 1.0.0 to a finished study with people. Until then, `0.x` says honestly that this has not
been tried in a university. A `0.x` release gets a DOI too, so a paper can cite it.
