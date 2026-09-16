import {createRoot} from "react-dom/client";
import "@fontsource/inter/latin-400.css";
import "@fontsource/inter/latin-500.css";
import "@fontsource/inter/latin-600.css";
import {normalizeQuery,replaceQuery} from "./query";
import {App} from "./App";
import "./style.css";
replaceQuery(normalizeQuery(location.search));
createRoot(document.getElementById("root")!).render(<App/>);
