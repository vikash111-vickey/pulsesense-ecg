import { register } from "node:module";
import { pathToFileURL } from "node:url";

const hookSrc = `
export async function resolve(specifier, context, nextResolve) {
  try {
    return await nextResolve(specifier, context);
  } catch (err) {
    if (err.code === "ERR_MODULE_NOT_FOUND" && (specifier.startsWith("./") || specifier.startsWith("../")) && !specifier.endsWith(".ts")) {
      return nextResolve(specifier + ".ts", context);
    }
    throw err;
  }
}
`;

register("data:text/javascript," + encodeURIComponent(hookSrc), pathToFileURL("./"));
