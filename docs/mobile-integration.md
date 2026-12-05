# DeMoSearch mobile integration

Use the checked-in [OpenAPI 3.1 specification](openapi.json) as the contract.
The running backend serves the same contract at `/openapi.json` and interactive
docs at `/docs`. Configure the service base URL and demo token outside source control.
Use a base URL reachable from the test device. A physical phone needs the
development machine's LAN address or a hosted URL.

1. Call `getHealth` on connection. Show the configured modes and label saved
   results when the server reports `replay`.
2. Call `submitAnalysis` with a named multipart file, `mode` and the bearer token.
   Use a still photo for 2D or a video for 3D. Let the HTTP client set the multipart
   boundary and supply a known content length. Keep the returned job ID so
   polling can resume after the user leaves the screen.
3. Poll the returned `status_url` about once per second. Show queued and running
   states. On failure, show the returned error and job ID. On HTTP 429, honor
   `Retry-After`. Use the same bearer token for polling and artifact downloads,
   resolving relative URLs against the configured service URL.
4. On success, render the returned scene. In 2D, display the prepared JPEG from
   `image_url` and position hold markers within the displayed image bounds.
   In 3D, download the GLB from `glb_url` and plot the non-null
   `position_glb` values in its coordinate frame. Keep hold IDs attached to the
   markers. Keep `unknown` types and nullable position arrays in client models.
   Hide scalar measurements listed in `scene.zero_filled_fields` even when the
   response value is zero.
5. For route selection, use the route grouping component or selected hold IDs.
   Call `preparePlannerInput` with candidate, start and finish IDs. Pass its
   returned `scene` to the external planner, then highlight the resulting
   sequence by hold ID. A planner that requires meters and a resolved up axis
   must check `units` and `up_axis` first.

Use the [server setup](demo-api.md) for GPU inference or a replay integration
run. The API's planner endpoint returns the selected input scene. The route
planner supplies the route itself.

## Prompt for a coding agent

> Build the DeMoSearch analysis flow in the current mobile app. In the
> supplied DeMoSearch repository and branch, follow `docs/openapi.json`
> and `docs/mobile-integration.md`. Implement photo and
> video submission, resumable polling, JPEG and GLB display with hold markers,
> and planner input selection. Make the base URL and bearer token configurable.
> Exercise 2D and 3D results and show queued, failed and unauthorized states.
> Use the planner available in this app for route generation.
