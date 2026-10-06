# EpicWorldModel project page

Project page for *EpicWorldModel: Exploration-driven Planning with Latent World Models* (NeurIPS 2026).
The layout and styling follow the [WorldFlow3D](https://github.com/princeton-computational-imaging/WorldFlow3D/tree/website) page.

Preview locally:

```bash
python3 -m http.server 8000   # then open http://localhost:8000
```

## Structure

- `index.html`: page content
- `static/css/styles.css`: styles (Bulma base + WorldFlow3D styles + page components)
- `static/js/main.js`: navigation, tabs, interactive charts and tables. All plotted numbers are in the data block at the top of this file.
- `assets/images/`: figures exported from the paper (webp)
- `assets/pdf/EpicWorldModel.pdf`: paper

## Adding the RoboCasa rollout videos

Put the videos in `assets/video/`. In the "Finding the Fridge in RoboCasa" section of `index.html`, replace the
`results-figure` image with the commented-out `rollout-videos` block above it. It holds one or two videos side by side and stacks them on mobile.

## TODO

- arXiv and code links (the `href="#"` buttons in the hero)
- personal page for Bowen Feng
