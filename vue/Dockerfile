FROM mcr.microsoft.com/playwright:v1.55.0-noble
WORKDIR /opt/grader
RUN npm install --omit=dev --ignore-scripts playwright@1.55.0 vue@3.5.13
COPY grade.cjs .
USER pwuser
ENTRYPOINT ["node", "grade.cjs"]
