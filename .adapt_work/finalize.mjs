import { pathToFileURL } from 'node:url';
import path from 'node:path';
const skill='C:/Users/admin/.codex/plugins/cache/openai-primary-runtime/presentations/26.1221.11919/skills/presentations';
const python='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1221-1159-0_26.1221.1159.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe';
const {finalizePresentation}=await import(pathToFileURL(skill+'/container_tools/artifact_tool_utils.mjs'));
const root=process.cwd(), b=path.join(root,'.adapt_work');
const result=await finalizePresentation({workspaceDir:root,candidatePath:path.join(b,'styled.pptx'),finalPath:path.join(root,'presentation','Projet_Pilules_Presentation_Actualisee.pptx'),pythonExecutable:python,integrityValidatorPath:skill+'/container_tools/inspect_presentation_package_integrity.py',layoutValidatorPath:skill+'/container_tools/inspect_presentation_layout_geometry.py',layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry'],explicitTotalSlideCount:15,requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[10],fontPolicy:{basis:'design',families:['Arial']},verifyArtifactToolImport:true,receiptPath:path.join(b,'validation.json')});
console.log(JSON.stringify(result));
