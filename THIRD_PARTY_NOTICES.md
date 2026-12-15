# Third-party resources and attribution

The repository contains team-written research code, numerical results and figures. Dataset utterances, pretrained model files, fine-tuned weights, third-party source trees and Python dependencies are obtained separately.

| Resource | Upstream declaration | Original source / citation |
| --- | --- | --- |
| Banking77 | CC BY 4.0 (upstream repository LICENSE) | [PolyAI task-specific-datasets](https://github.com/PolyAI-LDN/task-specific-datasets), [Casanueva et al., 2020](https://aclanthology.org/2020.nlp4convai-1.5/) |
| CLINC150 | CC BY 3.0 Unported (upstream LICENSE) | [clinc/oos-eval](https://github.com/clinc/oos-eval), [Larson et al., 2019](https://aclanthology.org/D19-1131/) |
| all-MiniLM-L6-v2 | Apache-2.0 declared in model card | [model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), revision in protocols/model_provenance.json |
| all-mpnet-base-v2 | Apache-2.0 declared in model card | [model card](https://huggingface.co/sentence-transformers/all-mpnet-base-v2), revision and weight hashes in protocols/model_provenance.json |

Sources checked on 15 December 2026: [Banking license](https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/LICENSE), [CLINC license](https://raw.githubusercontent.com/clinc/oos-eval/master/LICENSE), and the two upstream model cards. Model-card declarations are recorded as declarations; no separate model LICENSE file is asserted. Users downloading resources must follow their original licenses and attribution requirements.

The bundled tuple NPZ files contain row IDs and sampling order, without dataset utterances. Compact query outcome files contain IDs, labels and numerical retrieval outcomes. References describe the established methods on which this study builds. Fixed SBCL is presented as this project's calibrated source-weighting method and empirical investigation, without a first-source-weighting claim.

Python libraries are external dependencies; consult their respective distribution metadata and license files when redistributing a bundled environment. This repository does not distribute an environment or those libraries.

Codex assisted coding, writing and builds. The research ideas and scientific responsibility belong to the team. The report bibliography also records the Scientific Agent Skills workflow reference used during manuscript preparation.
