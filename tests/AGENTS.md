# Test policy

- Do not add tests whose purpose is to assert that an omitted constructor
  argument, class attribute, or function parameter equals its declared default.
- When an expected numerical result depends on a configurable parameter, pass
  that parameter explicitly in the test instead of relying on its default.
- Tests of meaningful behavior with omitted arguments remain appropriate,
  including calculations, geometry, output shapes, and physical properties.
