# Credits for the profile pictures

## The banner's brain: nxxcxx/Neural-Network (MIT)

The turning brain in `banner.svg` is drawn from every seventh vertex of
[`models/brain_vertex_low.obj`](https://github.com/nxxcxx/Neural-Network/blob/master/models/brain_vertex_low.obj)
in [nxxcxx/Neural-Network](https://github.com/nxxcxx/Neural-Network), the same
point cloud the particle brain on [exepert.com](https://www.exepert.com/) is
built from. The animation and the region callouts are EXEPERT's own. The callouts are illustrative, not a scan.

The project's licence file names no copyright holder. Its text:

```text
The MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

## The X-ray Vitruvian Man: brianj.seely's anatomy series (CC BY 4.0)

`vitruvian-xray.png` is made from two models in brianj.seely's anatomy series
(https://sketchfab.com/brianj.seely), each licensed under Creative Commons
Attribution 4.0 (https://creativecommons.org/licenses/by/4.0/):

- "Skeletal System" by brianj.seely, the bones:
  https://sketchfab.com/3d-models/skeletal-system-a16faac00e9944f7a80ed390844e221f
- "Digestive System" by brianj.seely, whose body shell is the skin:
  https://sketchfab.com/3d-models/digestive-system-2412d3f9bf17412db96b0718931a4efe

Changes: each surface was sampled into points (as for the landing page's
"Light atlas" hero model, more densely). The body shell was posed as a mesh
in Blender, rigged with weights smoothed across the hips, into
Leonardo da Vinci's Vitruvian Man (arms level and raised, legs together and
spread, each limb turned about its joint centre fitted to the bones), and
its two poses were merged into one surface, the arms cut free of the chest
where the sculpt pressed them to it (`vitruvian_body.py`). The bones were
turned with the same joints.
Both were drawn as an X-ray: the skin as a translucent shell, the bones glowing. The
circle, square and proportion callouts follow Leonardo's drawing (c. 1490,
public domain) and are illustrative. No mesh, texture or material is
redistributed. Drawn by `vitruvian_xray.py`.

## Everything else

- `lab-home.png` and `lab-ai.png` are screenshots of exepert.com.
- The pixel characters in the exepert-lanes and exepert-runner banners are
  original.
