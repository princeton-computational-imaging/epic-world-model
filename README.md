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

## RoboCasa rollout videos

The four NavigateKitchen rollouts live in `assets/video/` (one per kitchen, ordered like Scenes 1-4 of the paper's Fig. 8),
with first-frame posters in `assets/images/posters/`. They use the WorldFlow3D scene carousel: a single row of four on desktop
and a swipeable carousel below 1024px. To add a video, copy one `scene-carousel-item` block in `index.html`, add a
matching `scene-dot`, and create its poster with
`ffmpeg -i assets/video/NAME.mp4 -frames:v 1 -f image2pipe -vcodec png - | cwebp -q 80 -o assets/images/posters/NAME.webp -- -`.

## TODO

- Code link: the greyed-out "Code (soon)" button in the hero is a `<span class="... is-soon">`; turn it back into an `<a href="...">` and drop `is-soon` once the code is public
