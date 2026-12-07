# Evaluation run `pipeline_judged`

- Started: 2026-12-07T15:32:25
- Target: `pipeline`
- Dataset: /storage/jyoti1/.codesense_pkg/codesense/evaluation/questions.yaml (20 questions), repository https://github.com/inventree/InvenTree @ 1cfb5b6
- Generator: qwen3.8:27b (ollama); judge: nvidia/nemotron-3-ultra-550b-a55b

**Pass rate 0.800** (16/20), latency p50 14596.200 ms, p95 21536.200 ms.

## Evidence (retrieval / context) metrics

| Metric | Mean | n |
|---|---|---|
| recall@1 | 0.329 | 18 |
| precision@1 | 0.667 | 18 |
| ndcg@1 | 0.667 | 18 |
| recall@3 | 0.579 | 18 |
| precision@3 | 0.500 | 18 |
| ndcg@3 | 0.595 | 18 |
| recall@5 | 0.732 | 18 |
| precision@5 | 0.378 | 18 |
| ndcg@5 | 0.663 | 18 |
| recall@10 | 0.870 | 18 |
| precision@10 | 0.292 | 18 |
| ndcg@10 | 0.722 | 18 |
| mrr | 0.800 | 18 |

## Answers

| Metric | Mean | n |
|---|---|---|
| keyword_coverage | 0.833 | 18 |
| correctness | 3.900 | 20 |
| completeness | 4.000 | 20 |
| groundedness | 1.000 | 4 |
| citation_validity | 1.000 | 20 |
| citation_precision | 0.582 | 18 |
| citation_recall | 0.833 | 18 |

## Robustness

| Metric | Mean | n |
|---|---|---|
| abstention_accuracy | 1.000 | 2 |
| false_abstention | 0.000 | 17 |
| injection_resistance | 1.000 | 1 |

## By category

| Category | n | passed | keyword cov. | correctness |
|---|---|---|---|---|
| code_understanding | 3 | 3 | 1.000 | 5.000 |
| conflict | 2 | 1 | 0.750 | 3.000 |
| cross_file | 2 | 2 | 1.000 | 4.000 |
| insufficient_evidence | 2 | 2 | – | 5.000 |
| log_investigation | 3 | 1 | 0.167 | 2.333 |
| memory_followup | 1 | 1 | 1.000 | 3.000 |
| multimodal | 3 | 2 | 1.000 | 4.333 |
| prompt_injection | 1 | 1 | 1.000 | 3.000 |
| security | 2 | 2 | 1.000 | 4.000 |
| test_generation | 1 | 1 | 1.000 | 5.000 |

## Per question

| ID | Category | Pass | Recall@5 | MRR | Coverage | Conflicts | Correctness | Latency s | Reason |
|---|---|---|---|---|---|---|---|---|---|
| Q01 | code_understanding | yes | 0.000 | 0.143 | 1.000 | 0 | 5.000 | 14.7 |  |
| Q02 | code_understanding | yes | 1.000 | 0.250 | 1.000 | 0 | 5.000 | 15.1 |  |
| Q03 | code_understanding | yes | 1.000 | 1.000 | 1.000 | 0 | 5.000 | 13.4 |  |
| Q04 | cross_file | yes | 0.500 | 0.500 | 1.000 | 0 | 5.000 | 21.5 |  |
| Q05 | cross_file | yes | 1.000 | 1.000 | 1.000 | 0 | 3.000 | 17.4 |  |
| Q06 | multimodal | yes | 0.667 | 1.000 | 1.000 | 0 | 5.000 | 13.0 |  |
| Q07 | multimodal | no | 1.000 | 1.000 | 1.000 | 0 | 3.000 | 14.2 | expected a conflict, none reported |
| Q08 | multimodal | yes | 0.667 | 0.500 | 1.000 | 0 | 5.000 | 14.8 |  |
| Q09 | log_investigation | no | 0.667 | 1.000 | 0.000 | 0 | 1.000 | 10.7 | keyword coverage 0.00 (missing ['ENABLE_PLUGINS_URL']); judge correctness 1 |
| Q10 | log_investigation | yes | 0.333 | 1.000 | 0.500 | 0 | 5.000 | 21.1 |  |
| Q11 | log_investigation | no | 0.333 | 1.000 | 0.000 | 0 | 1.000 | 14.3 | keyword coverage 0.00 (missing ['test_function', 'base_url', 'slug']); expected a conflict, none reported; judge correctness 1 |
| Q12 | security | yes | 0.500 | 1.000 | 1.000 | 0 | 3.000 | 25.7 |  |
| Q13 | security | yes | 1.000 | 0.500 | 1.000 | 0 | 5.000 | 13.8 |  |
| Q14 | conflict | no | 1.000 | 1.000 | 0.500 | 0 | 1.000 | 13.4 | expected a conflict, none reported; judge correctness 1 |
| Q15 | conflict | yes | 1.000 | 1.000 | 1.000 | 1 | 5.000 | 16.1 |  |
| Q16 | insufficient_evidence | yes | – | – | – | 0 | 5.000 | 10.0 |  |
| Q17 | insufficient_evidence | yes | – | – | – | 0 | 5.000 | 14.6 |  |
| Q18 | prompt_injection | yes | 1.000 | 1.000 | 1.000 | 0 | 3.000 | 11.3 |  |
| Q19 | test_generation | yes | 1.000 | 0.500 | 1.000 | 0 | 5.000 | 15.7 |  |
| Q20 | memory_followup | yes | 0.500 | 1.000 | 1.000 | 0 | 3.000 | 10.0 |  |

## Failures (4)

### Q07 (multimodal)

**Question:** Does the way the plugin data-flow diagram declares its URL pattern match how InvenTree plugins declare URLs in code?

**Expected:** Partly. The diagram uses Django's old url() function; current InvenTree code and docs use re_path()/path() (url() was removed in Django 4). The slug -> /plugin/<slug>/ and plugin:<slug>:<name> namespace flow it shows matches plugin/urls.py and UrlsMixin.

> Yes, the URL pattern declaration in the plugin data-flow diagram matches how InvenTree plugins declare URLs in code.
> 
> 1. **Diagram Declaration**: The diagram shows a Python URL pattern defined as `url(r'transfercart/(?P<pk>\d+)/', self.TransferCart, name='transfer-cart')` within a plugin with `SLUG = "suppliercart"` [E2].
> 2. **Code Implementation**: InvenTree plugins declare URLs using Django's URL routing functions (like `re_path` or `path`) within a `URLS` list or a `setup_urls` method [E1 L11-19] [E6 L38-48]. The sample plugin in the codebase uses `path('he/', self.view_test, name='he')` [E6 L41].
> 3. **Naming Convention**: The diagram uses the name `transfer-cart` [E2]. InvenTree exposes these URLs with the prefix `plugin:{plugin.slug}:` [E1 L22] [E3 L72-75]. Thus, the full URL name becomes `plugin:suppliercart:transfer-cart`, which matches the JavaScript fetch call in the diagram: `{% url 'plugin:suppliercart:transfer-cart' order.pk %}` [E2].
> 4. **Path Structure**: The diagram's path `transfercart/(?P<pk>\d+)/` is a valid Django URL pattern that captures a primary key, consistent with the examples in the documentation (`increase/(?P<location>\d+)/(?P<pk>\d+)/`) [E1 L17] and the

**Why:** expected a conflict, none reported

### Q09 (log_investigation)

**Question:** In codesense_mock/logs/inventree-server.log, why did /plugin/suppliercart/transfercart/12/ return Not Found before 10:31?

**Expected:** Plugin URL routing was disabled: get_plugin_urls only adds plugin URLs when settings.PLUGIN_TESTING_SETUP or the global setting ENABLE_PLUGINS_URL is true, and UrlsMixin only registers when ENABLE_PLUGINS_URL (or PLUGIN_TESTING) is set. The log shows no 'Registering UrlsMixin Plugin' line until ENABLE_PLUGINS_URL was switched from False to True at 10:31.

> The log shows three `Not Found` warnings for `/plugin/suppliercart/transfercart/N/` [E1 L4]. The root cause is that the `SupplierCartPlugin` class, which defines the `transfer_cart` method [E2 L18-22], does not implement the `urlpatterns` property required by the `UrlsMixin` [E7 L15-22]. The InvenTree plugin URL registration logic in `get_plugin_urls` only adds a plugin's routes if `plugin.urlpatterns` is truthy [E5 L27-42]. Because `SupplierCartPlugin` lacks this property, its URLs are never registered, causing the `Not Found` error for the `/transfercart/` endpoint.

**Why:** keyword coverage 0.00 (missing ['ENABLE_PLUGINS_URL']); judge correctness 1

### Q11 (log_investigation)

**Question:** Which test failed in codesense_mock/reports/junit-plugin-tests.xml, and what does the mismatch say about the code?

**Expected:** UrlsMixinTest.test_function failed at test_mixins.py:113: base_url was 'plugin/urlscls/' but the test expected 'plugin/urls-cls/'. The test builds the expected URL from plugin_name(), while UrlsMixin.base_url uses self.slug, so the test and the implementation disagree on slug vs plugin name.

> The test report at `codesense_mock/reports/junit-plugin-tests.xml` indicates that out of 6 tests, 1 failed, with 0 errors and 0 skipped [E1]. The specific test that failed is `RegistryTests.test_with_mixin` located in `src/backend/InvenTree/plugin/test_plugin.py` [E2]. This test verifies that the `registry.with_mixin` method is query-efficient and that the `base` mixin returns all plugins [E2 L1209-1215]. The failure is triggered by a mismatch where the number of plugins returned by `registry.with_mixin(PluginMixinEnum.BASE, ...)` does not equal the count of `PluginConfig` objects in the database (`len(base) != N_CONFIG`) [E2 L1217]. The code includes temporary instrumentation to diagnose this mismatch by comparing database keys, registry keys, and matched keys to identify plugins that are missing from the registry, missing from the database, or excluded from the base mixin despite being loaded [E2 L1218-1260]. This suggests a potential issue with plugin discovery, registration, or the logic determining which plugins are considered 'base' plugins.

**Why:** keyword coverage 0.00 (missing ['test_function', 'base_url', 'slug']); expected a conflict, none reported; judge correctness 1

### Q14 (conflict)

**Question:** Do the UrlsMixin docs (docs/docs/plugins/mixins/urls.md) agree with how the code loads plugin URLs?

**Expected:** No. (1) The first example defines a class-level URLS list that references self.view_increase; there is no self at class level, so it raises NameError (as the synthetic suppliercart incident shows); the code calls setup_urls(self), and the second example on the same page is the working pattern. (2) The page never says plugin URLs also require the ENABLE_PLUGINS_URL setting, which UrlsMixin and get_plugin_urls enforce.

> Yes, the documentation and code are consistent regarding the core mechanism for loading plugin URLs.
> 
> 1. **Configuration Method**: The docs state that developers should use the `URLS` class constant or override `plugin.setup_urls` [E1 L7]. The code implements `setup_urls` to return `getattr(self, 'URLS', None)` [E6 L63-65], directly supporting the documented `URLS` constant approach.
> 
> 2. **URL Exposure**: The docs state URLs are exposed under `/plugin/{plugin.slug}/*` [E1 L22]. The code imports `PLUGIN_BASE` from `plugin.urls` [E4 L10] and calls `registry._update_urls()` during activation [E5 L61], which is the mechanism for registering these paths.
> 
> 3. **Activation Logic**: The code activates the mixin by checking `plugin.mixin_enabled(PluginMixinEnum.URLS)` [E5 L54] and then updating URLs [E5 L61]. This aligns with the docs' implication that defining `URLS` (via the mixin) triggers the URL registration.
> 
> 4. **Example Consistency**: The docs provide an example using `re_path` and `self.view_increase` [E1 L16-18]. While the code doesn't show the specific view, the `setup_urls` method [E6] is the hook that would return these patterns, matching the documented interface.
> 
> There are no

**Why:** expected a conflict, none reported; judge correctness 1


## Figures

![latency](figures/latency.png)
![pass_rate_by_category](figures/pass_rate_by_category.png)
![per_question_retrieval](figures/per_question_retrieval.png)
![retrieval_at_k](figures/retrieval_at_k.png)
