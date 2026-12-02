# End-to-end error analysis

Predictions file: e2e&#95;final&#95;heldout&#95;predictions&#46;csv

- Evaluated claims: 90
- Correct: 56
- Misclassified: 34

## Gold SUPPORTED → predicted REFUTED (3)

| Claim | Gold | Predicted | Confidence | Top evidence title |
| --- | --- | --- | --- | --- |
| All hematopoietic stem cells segregate their chromosomes randomly&#46; | SUPPORTED | REFUTED | 0&#46;9947168231010437 | Haematopoietic stem cells do not asymmetrically segregate chromosomes or retain BrdU |
| There is an inverse relationship between hip fractures and statin use&#46; | SUPPORTED | REFUTED | 0&#46;9937426447868347 | HMG&#45;CoA reductase inhibitors and the risk of hip fractures in elderly patients&#46; |
| Rapid phosphotransfer rates govern fidelity in two component systems | SUPPORTED | REFUTED | 0&#46;9793041944503784 | Specificity Residues Determine Binding Affinity for Two&#45;Component Signal Transduction Systems |

## Gold SUPPORTED → predicted NEI (6)

| Claim | Gold | Predicted | Confidence | Top evidence title |
| --- | --- | --- | --- | --- |
| Hyperfibrinogenemia increases rates of femoropopliteal bypass thrombosis&#46; | SUPPORTED | NEI | 0&#46;9977911710739136 | Influence of smoking and plasma factors on patency of femoropopliteal vein grafts&#46; |
| APOE4 expression in iPSC&#45;derived neurons increases AlphaBeta production and tau phosphorylation causing GABA neuron degeneration&#46; | SUPPORTED | NEI | 0&#46;9985538125038147 | Gain of toxic Apolipoprotein E4 effects in Human iPSC&#45;Derived Neurons Is Ameliorated by a Small&#45;Molecule Structure Corrector |
| Assembly of invadopodia is triggered by focal generation of phosphatidylinositol&#45;3&#44;4&#45;biphosphate and the activation of the nonreceptor tyrosine kinase Src&#46; | SUPPORTED | NEI | 0&#46;9916926622390747 | D3 phosphoinositides and outside&#45;in integrin signaling by glycoprotein IIb&#45;IIIa mediate platelet actin assembly and filopodial extension induced by phorbol 12&#45;myristate 13&#45;acetate&#46; |
| PDPN promotes efficient motility along stromal surfaces by activating the C&#45;type lectin receptor to rearrange the actin cytoskeleton in dendritic cells&#46; | SUPPORTED | NEI | 0&#46;9910126328468323 | Podoplanin&#45;Rich Stromal Networks Induce Dendritic Cell Motility via Activation of the C&#45;type Lectin Receptor CLEC&#45;2 |
| The severity of cardiac involvement in amyloidosis can be described by the degree of transmurality of late gadolinium enhancement in MRI&#46; | SUPPORTED | NEI | 0&#46;9778972268104553 | Prognostic Value of Late Gadolinium Enhancement Cardiovascular Magnetic Resonance in Cardiac Amyloidosis |
| The sliding activity of kinesin&#45;8 protein Kip3 promotes bipolar spindle assembly&#46; | SUPPORTED | NEI | 0&#46;9959688186645508 | Microtubule sliding activity of a kinesin&#45;8 promotes spindle assembly and spindle length control |

## Gold REFUTED → predicted SUPPORTED (6)

| Claim | Gold | Predicted | Confidence | Top evidence title |
| --- | --- | --- | --- | --- |
| TNFAIP3 is a tumor suppressor in glioblastoma&#46; | REFUTED | SUPPORTED | 0&#46;9918124675750732 | Targeting A20 Decreases Glioma Stem Cell Survival and Tumor Growth |
| Leuko&#45;increased blood increases infectious complications in red blood cell transfusion&#46; | REFUTED | SUPPORTED | 0&#46;4749191999435425 | Clinical outcomes following institution of the Canadian universal leukoreduction program for red blood cell transfusions&#46; |
| CR is associated with higher methylation age&#46; | REFUTED | SUPPORTED | 0&#46;8863620162010193 | DNA methylation age of human tissues and cell types |
| New drugs for tuberculosis often do not penetrate the necrotic portion of a tuberculosis lesion in high concentrations&#46; | REFUTED | SUPPORTED | 0&#46;84958416223526 | The association between sterilizing activity and drug distribution into tuberculosis lesions |
| Occupancy of ribosomes by IncRNAs do not make functional peptides&#46; | REFUTED | SUPPORTED | 0&#46;8646001219749451 | Ribosome Profiling Provides Evidence that Large Noncoding RNAs Do Not Encode Proteins |
| UCB T cells reduce TCR diversity after transplantation&#46; | REFUTED | SUPPORTED | 0&#46;9798440933227539 | Quantitative assessment of T&#45;cell repertoire recovery after hematopoietic stem cell transplantation |

## Gold REFUTED → predicted NEI (5)

| Claim | Gold | Predicted | Confidence | Top evidence title |
| --- | --- | --- | --- | --- |
| A total of 1&#44;000 people in the UK are asymptomatic carriers of vCJD infection&#46; | REFUTED | NEI | 0&#46;9994140863418579 | Research Letters |
| Non&#45;invasive ventilation use should be decreased if there is inadequate response to conventional treatment&#46; | REFUTED | NEI | 0&#46;9961583018302917 | Cost effectiveness of ward based non&#45;invasive ventilation for acute exacerbations of chronic obstructive pulmonary disease&#58; economic analysis of randomised controlled trial&#46; |
| Ribosomopathies have a low degree of cell and tissue specific pathology&#46; | REFUTED | NEI | 0&#46;9932571649551392 | Review article |
| The genomic aberrations found in matasteses are very similar to those found in the primary tumor&#46; | REFUTED | NEI | 0&#46;9963634610176086 | Comprehensive genomic characterization defines human glioblastoma genes and core pathways |
| Replacement of histone H2A with H2A&#46;Z slows gene activation in yeasts by stabilizing &#43;1 nucleosomes&#46; | REFUTED | NEI | 0&#46;9955719709396362 | Stepwise Histone Replacement by SWR1 Requires Dual Activation with Histone H2A&#46;Z and Canonical Nucleosome |

## Gold NEI → predicted SUPPORTED (9)

| Claim | Gold | Predicted | Confidence | Top evidence title |
| --- | --- | --- | --- | --- |
| Cytosolic proteins bind to iron&#45;responsive elements on mRNAs coding for DMT1&#46; Cytosolic proteins bind to iron&#45;responsive elements on mRNAs coding for proteins involved in iron uptake&#46; | NEI | SUPPORTED | 0&#46;867782711982727 | Multiple RNA surveillance pathways limit aberrant expression of iron uptake mRNAs and prevent iron toxicity in S&#46; cerevisiae&#46; |
| Alizarin forms hydrogen bonds with residues involved in PGAM1 substrate binding&#46; | NEI | SUPPORTED | 0&#46;44967538118362427 | Key interactions by conserved polar amino acids located at the transmembrane helical boundaries in Class B GPCRs modulate activation&#44; effector specificity and biased signalling in the glucagon&#45;like peptide&#45;1 receptor&#46; |
| The deregulated and prolonged activation of monocytes has deleterious effects in inflammatory diseases&#46; | NEI | SUPPORTED | 0&#46;9900444746017456 | Subpopulations of mouse blood monocytes differ in maturation stage and inflammatory response&#46; |
| The PRR MDA5 has a central DExD&#47;H RNA helices domain&#46; | NEI | SUPPORTED | 0&#46;4338821768760681 | Loss of DExD&#47;H box RNA helicase LGP2 manifests disparate antiviral responses&#46; |
| Aspirin inhibits the production of PGE2&#46; | NEI | SUPPORTED | 0&#46;9796957969665527 | Novel Functional Sets of Lipid&#45;Derived Mediators with Antiinflammatory Actions Generated from Omega&#45;3 Fatty Acids via Cyclooxygenase 2–Nonsteroidal Antiinflammatory Drugs and Transcellular Processing |
| Febrile seizures reduce the threshold for development of epilepsy&#46; | NEI | SUPPORTED | 0&#46;5822622179985046 | Febrile seizures in the developing brain result in persistent modification of neuronal excitability in limbic circuits |
| Cold exposure reduces BAT recruitment&#46; | NEI | SUPPORTED | 0&#46;6565150618553162 | Cold Exposure Promotes Atherosclerotic Plaque Growth and Instability via UCP1&#45;Dependent Lipolysis |
| Immune responses result in the development of inflammatory Th17 cells and anti&#45;inflammatory iTregs&#46; | NEI | SUPPORTED | 0&#46;9360443949699402 | IL&#45;23–responsive innate lymphoid cells are increased in inflammatory bowel disease |
| 0&#45;dimensional biomaterials show inductive properties&#46; | NEI | SUPPORTED | 0&#46;4451625347137451 | Epithelial and mesenchymal subpopulations within normal basal breast cell lines exhibit distinct stem cell&#47;progenitor properties&#46; |

## Gold NEI → predicted REFUTED (5)

| Claim | Gold | Predicted | Confidence | Top evidence title |
| --- | --- | --- | --- | --- |
| Statins increase blood cholesterol&#46; | NEI | REFUTED | 0&#46;9991998076438904 | Pleiotropic effects of statins&#46; |
| The benefits of colchicine were achieved with effective widespread use of secondary prevention strategies such as high&#45;dose statins&#46; | NEI | REFUTED | 0&#46;9133093953132629 | Statins in the primary prevention of cardiovascular disease |
| Integrating classroom&#45;based collaborative learning with Web&#45;based collaborative learning leads to subpar class performance | NEI | REFUTED | 0&#46;9208391308784485 | Functional outcomes of multi&#45;condition collaborative care and successful ageing&#58; results of randomised trial |
| Cold exposure increases BAT recruitment&#46; | NEI | REFUTED | 0&#46;982104480266571 | Cold Exposure Promotes Atherosclerotic Plaque Growth and Instability via UCP1&#45;Dependent Lipolysis |
| There is no association between HNF4A mutations and diabetes risks&#46; | NEI | REFUTED | 0&#46;9985424280166626 | Macrosomia and Hyperinsulinaemic Hypoglycaemia in Patients with Heterozygous Mutations in the HNF4A Gene |
