# Does your calibration fit a relative-depth prediction in the right space?

Networks such as Depth Anything V2 predict **inverse** depth up to an unknown scale and shift. Fit the two numbers to
`1 / depth` and invert afterwards. Fitting them straight to depth bends the mapped ground of tilted images.

```
python perfect_prediction_test.py
```

Needs only `numpy`. It gives both fits a perfect prediction of flat ground seen at 0, 15, 30 and 45 degrees:

* the fit in inverse depth returns zero error;
* the fit in depth does not, and maps the middle of the image too low by about `H k^2 / 3`
  (`H` = flying height, `k = tan(tilt) * tan(vertical_fov / 2)`).

To test your own pipeline, replace the flat-ground depth `z` with the reference depth of one of your tilted images
(valid pixels, 1-D array).

This script reproduces the test and the formula of the letter. It does not reproduce the experiments on the
AerialMetric, WildUAV and WHU data, which need those datasets and the network weights.
