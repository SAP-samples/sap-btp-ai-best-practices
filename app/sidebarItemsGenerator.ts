import type { Options } from "@docusaurus/plugin-content-docs";

const sidebarItemsGenerator: NonNullable<Options["sidebarItemsGenerator"]> = async ({ defaultSidebarItemsGenerator, ...args }) => {
  const generatedItems = await defaultSidebarItemsGenerator(args);
  type Items = typeof generatedItems;
  const agenticPageOrder = [
    "technical-view/agentic-ai/concepts/agentic-ai-concepts-explained",
    "technical-view/agentic-ai/concepts/joule-studio-extending-ai-agents",
    "technical-view/agentic-ai/concepts/joule-studio-ai-agents",
    "technical-view/agentic-ai/concepts/pro-code-ai-agents",
    "technical-view/agentic-ai/concepts/joule-agent-builder"
  ];

  const aiServicesPageOrder = [
    "technical-view/ai-services/sap-document-ai",
    "technical-view/ai-services/sap-rpt",
    "technical-view/ai-services/sap-rpt-ts",
    "technical-view/ai-services/sap-rpt-decisions",
    "technical-view/ai-services/custom-joule-skills",
    "technical-view/ai-services/sap-translation-hub",
    "technical-view/ai-services/application-and-ai-consumption-monitoring"
  ];

  function sortItemsByOrder(items: Items, order: string[]): Items {
    return [...items].sort((left, right) => {
      const position = (entry: Items[number]) => {
        const index = entry.type === "doc" ? order.indexOf(entry.id) : -1;
        return index < 0 ? order.length : index;
      };
      return position(left) - position(right);
    });
  }

  function transformSidebar(items: Items): Items {
    return items.flatMap((item): Items => {
      if (item.type !== "category") return [item];
      if (item.label === "Agentic AI Concepts") {
        return sortItemsByOrder(item.items, agenticPageOrder);
      }
      if (item.label === "AI Services") {
        return [{ ...item, items: sortItemsByOrder(transformSidebar(item.items), aiServicesPageOrder) }];
      }
      return [{ ...item, items: transformSidebar(item.items) }];
    });
  }

  return transformSidebar(generatedItems);
};

export default sidebarItemsGenerator;
